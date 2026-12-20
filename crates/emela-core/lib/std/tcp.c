/* Host functions for SystemTcp on C (`@external(c, "./tcp.c", ...)` in tcp.emel), the counterpart
 * of tcp.mjs.
 *
 * Connections are non-blocking POSIX sockets. Name resolution uses `getaddrinfo` on another
 * thread (it may block); the runtime thread is woken through a pipe registered with
 * `em_on_readable`. Connect, read and write wait with `em_on_writable` / `em_on_readable`
 * (`[ext.c-host]`, `[api.std.tcp]`, `[target.native.event-loop]`).
 *
 * Operations return an outcome handle instead of failing: `{ error, message, conn, bytes }`.
 * `error` is "" on success, "End" when `read` reached the end of the stream, the name of an Emela
 * error, or the name of a defect ("Foreign", "ReadBusy", "WriteBusy") that the handler raises.
 *
 * `upgrade_tls` has no C binding yet (`[api.std.tcp]`). */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include "emela.h"

typedef struct emela_tcp_conn emela_tcp_conn;
typedef struct emela_tcp_registry emela_tcp_registry;
typedef struct emela_tcp_outcome emela_tcp_outcome;
typedef struct emela_tcp_connect_ctx emela_tcp_connect_ctx;

struct emela_tcp_registry {
  bool released;
  emela_tcp_conn *open;
};

struct emela_tcp_conn {
  emela_tcp_registry *registry;
  int fd;
  bool closed;
  bool ended;
  bool lost;
  bool reading;
  bool writing;
  int err;
  int32_t pending_max;
  emela_tcp_conn *next;
};

struct emela_tcp_outcome {
  const char *error;
  char *message;
  emela_tcp_conn *conn;
  uint8_t *bytes;
  size_t bytes_len;
};

/* A connect in flight: DNS on a worker thread, then non-blocking connect on the runtime thread. */
struct emela_tcp_connect_ctx {
  emela_tcp_registry *registry;
  em_task *task;
  char *host;
  int port;
  int wake[2];
  pthread_mutex_t lock;
  bool cancelled;
  bool dns_done;
  int gai_error;
  struct addrinfo *addrs;
  struct addrinfo *cursor;
  int fd;
  unsigned refs;
};

static void *emela_tcp_alloc(size_t n) {
  void *p = calloc(1, n == 0 ? 1 : n);
  if (p == NULL) {
    fputs("emela: out of memory\n", stderr);
    abort();
  }
  return p;
}

static char *emela_tcp_strdup(const char *s) {
  size_t n = strlen(s);
  char *c = emela_tcp_alloc(n + 1);
  memcpy(c, s, n + 1);
  return c;
}

static emela_tcp_outcome *emela_tcp_ok(void) {
  emela_tcp_outcome *o = emela_tcp_alloc(sizeof(emela_tcp_outcome));
  o->error = "";
  return o;
}

static emela_tcp_outcome *emela_tcp_failed(const char *error, char *message) {
  emela_tcp_outcome *o = emela_tcp_ok();
  o->error = error;
  o->message = message;
  return o;
}

static void emela_tcp_complete(em_task *task, emela_tcp_outcome *o) { em_complete_handle(task, o); }

static void emela_tcp_set_nonblock(int fd) {
  int flags = fcntl(fd, F_GETFL);
  if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  fcntl(fd, F_SETFD, FD_CLOEXEC);
}

/* Closes the socket. The connection stays in the registry until release: Emela keeps the handle
 * (`[ext.host-type]`), and a later operation must still see it as closed or Foreign. */
static void emela_tcp_shut(emela_tcp_conn *conn) {
  if (conn->closed) return;
  conn->closed = true;
  if (conn->fd >= 0) {
    close(conn->fd);
    conn->fd = -1;
  }
}

static emela_tcp_conn *emela_tcp_adopt(emela_tcp_registry *registry, int fd) {
  emela_tcp_conn *conn = emela_tcp_alloc(sizeof(emela_tcp_conn));
  conn->registry = registry;
  conn->fd = fd;
  conn->next = registry->open;
  registry->open = conn;
  return conn;
}

static bool emela_tcp_foreign(emela_tcp_registry *registry, emela_tcp_conn *conn) {
  return conn == NULL || conn->registry != registry || registry->released;
}

static emela_tcp_outcome *emela_tcp_classify_errno(int e) {
  if (e == ECONNRESET || e == EPIPE || e == ECONNABORTED || e == ENOTCONN || e == ETIMEDOUT) {
    return emela_tcp_failed("ConnectionClosed", emela_tcp_strdup(""));
  }
  return emela_tcp_failed("TcpFailure", emela_tcp_strdup(strerror(e)));
}

static emela_tcp_outcome *emela_tcp_broken(emela_tcp_conn *conn) {
  if (conn->closed || conn->lost) return emela_tcp_failed("ConnectionClosed", emela_tcp_strdup(""));
  if (conn->err != 0) return emela_tcp_classify_errno(conn->err);
  return NULL;
}

/* ---- Registry ---- */

void *emela_tcp_open_registry(void) {
  return emela_tcp_alloc(sizeof(emela_tcp_registry));
}

void emela_tcp_release_registry(void *registry) {
  emela_tcp_registry *r = registry;
  r->released = true;
  while (r->open != NULL) {
    emela_tcp_conn *conn = r->open;
    r->open = conn->next;
    emela_tcp_shut(conn);
    free(conn);
  }
  free(r);
}

/* ---- Outcome accessors ---- */

char *emela_tcp_outcome_error(void *o) {
  return emela_tcp_strdup(((emela_tcp_outcome *)o)->error);
}

char *emela_tcp_outcome_message(void *o) {
  const char *m = ((emela_tcp_outcome *)o)->message;
  return emela_tcp_strdup(m != NULL ? m : "");
}

void *emela_tcp_outcome_connection(void *o) { return ((emela_tcp_outcome *)o)->conn; }

em_bytes emela_tcp_outcome_bytes(void *o) {
  emela_tcp_outcome *out = o;
  em_bytes r = {NULL, out->bytes_len};
  if (out->bytes_len == 0) return r;
  r.data = emela_tcp_alloc(out->bytes_len);
  memcpy(r.data, out->bytes, out->bytes_len);
  return r;
}

void emela_tcp_outcome_release(void *o) {
  emela_tcp_outcome *out = o;
  free(out->message);
  free(out->bytes);
  free(out);
}

/* ---- Connect ---- */

static void emela_tcp_connect_free_addrs(emela_tcp_connect_ctx *ctx) {
  if (ctx->addrs != NULL) {
    freeaddrinfo(ctx->addrs);
    ctx->addrs = NULL;
    ctx->cursor = NULL;
  }
}

static void emela_tcp_connect_close_wake(emela_tcp_connect_ctx *ctx) {
  if (ctx->wake[0] >= 0) {
    close(ctx->wake[0]);
    ctx->wake[0] = -1;
  }
  if (ctx->wake[1] >= 0) {
    close(ctx->wake[1]);
    ctx->wake[1] = -1;
  }
}

static void emela_tcp_connect_release(emela_tcp_connect_ctx *ctx) {
  pthread_mutex_lock(&ctx->lock);
  if (ctx->refs > 1) {
    ctx->refs--;
    pthread_mutex_unlock(&ctx->lock);
    return;
  }
  pthread_mutex_unlock(&ctx->lock);
  emela_tcp_connect_free_addrs(ctx);
  emela_tcp_connect_close_wake(ctx);
  if (ctx->fd >= 0) close(ctx->fd);
  free(ctx->host);
  pthread_mutex_destroy(&ctx->lock);
  free(ctx);
}

static void emela_tcp_connect_finish(emela_tcp_connect_ctx *ctx, emela_tcp_outcome *o) {
  em_task *task = ctx->task;
  emela_tcp_connect_release(ctx);
  emela_tcp_complete(task, o);
}

static emela_tcp_outcome *emela_tcp_classify_connect(int e) {
  if (e == ECONNREFUSED) return emela_tcp_failed("ConnectionRefused", emela_tcp_strdup(""));
  return emela_tcp_failed("TcpFailure", emela_tcp_strdup(strerror(e)));
}

static void emela_tcp_connect_try(emela_tcp_connect_ctx *ctx);

static void emela_tcp_connect_on_writable(em_task *task, void *v) {
  emela_tcp_connect_ctx *ctx = v;
  (void)task;
  int err = 0;
  socklen_t len = sizeof(err);
  if (getsockopt(ctx->fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) err = errno;
  if (err == 0) {
    emela_tcp_conn *conn = emela_tcp_adopt(ctx->registry, ctx->fd);
    ctx->fd = -1;
    emela_tcp_outcome *o = emela_tcp_ok();
    o->conn = conn;
    emela_tcp_connect_finish(ctx, o);
    return;
  }
  close(ctx->fd);
  ctx->fd = -1;
  ctx->cursor = ctx->cursor->ai_next;
  if (ctx->cursor != NULL) {
    emela_tcp_connect_try(ctx);
    return;
  }
  emela_tcp_connect_finish(ctx, emela_tcp_classify_connect(err));
}

static void emela_tcp_connect_try(emela_tcp_connect_ctx *ctx) {
  int last_err = ECONNREFUSED;
  while (ctx->cursor != NULL) {
    struct addrinfo *ai = ctx->cursor;
    int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) {
      last_err = errno;
      ctx->cursor = ai->ai_next;
      continue;
    }
    emela_tcp_set_nonblock(fd);
    int rc;
    do {
      rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
    } while (rc < 0 && errno == EINTR);
    if (rc == 0) {
      emela_tcp_conn *conn = emela_tcp_adopt(ctx->registry, fd);
      emela_tcp_outcome *o = emela_tcp_ok();
      o->conn = conn;
      emela_tcp_connect_finish(ctx, o);
      return;
    }
    if (errno == EINPROGRESS) {
      ctx->fd = fd;
      em_on_writable(fd, ctx->task, emela_tcp_connect_on_writable, ctx);
      return;
    }
    last_err = errno;
    close(fd);
    ctx->cursor = ai->ai_next;
  }
  emela_tcp_connect_finish(ctx, emela_tcp_classify_connect(last_err));
}

static void emela_tcp_connect_on_dns(em_task *task, void *v) {
  emela_tcp_connect_ctx *ctx = v;
  (void)task;
  char byte;
  while (read(ctx->wake[0], &byte, 1) > 0) {
  }
  emela_tcp_connect_close_wake(ctx);

  pthread_mutex_lock(&ctx->lock);
  bool cancelled = ctx->cancelled;
  int gai = ctx->gai_error;
  pthread_mutex_unlock(&ctx->lock);
  if (cancelled) {
    emela_tcp_connect_finish(ctx, emela_tcp_failed("TcpFailure", emela_tcp_strdup("aborted")));
    return;
  }
  if (gai != 0) {
    bool missing = gai == EAI_NONAME;
#ifdef EAI_NODATA
    missing = missing || gai == EAI_NODATA;
#endif
#ifdef EAI_ADDRFAMILY
    missing = missing || gai == EAI_ADDRFAMILY;
#endif
    if (missing) {
      emela_tcp_connect_finish(ctx, emela_tcp_failed("HostNotFound", emela_tcp_strdup("")));
    } else {
      emela_tcp_connect_finish(
          ctx, emela_tcp_failed("TcpFailure", emela_tcp_strdup(gai_strerror(gai))));
    }
    return;
  }
  ctx->cursor = ctx->addrs;
  emela_tcp_connect_try(ctx);
}

static void emela_tcp_connect_on_cancel(em_task *task, void *v) {
  emela_tcp_connect_ctx *ctx = v;
  pthread_mutex_lock(&ctx->lock);
  ctx->cancelled = true;
  pthread_mutex_unlock(&ctx->lock);
  if (ctx->fd >= 0) {
    close(ctx->fd);
    ctx->fd = -1;
  }
  emela_tcp_connect_finish(ctx, emela_tcp_failed("TcpFailure", emela_tcp_strdup("aborted")));
  (void)task;
}

static void *emela_tcp_dns_thread(void *v) {
  emela_tcp_connect_ctx *ctx = v;
  char port[16];
  snprintf(port, sizeof(port), "%d", ctx->port);
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_family = AF_UNSPEC;
  struct addrinfo *addrs = NULL;
  int gai = getaddrinfo(ctx->host, port, &hints, &addrs);

  pthread_mutex_lock(&ctx->lock);
  ctx->gai_error = gai;
  ctx->addrs = addrs;
  ctx->dns_done = true;
  bool cancelled = ctx->cancelled;
  int wake = ctx->wake[1];
  pthread_mutex_unlock(&ctx->lock);

  if (!cancelled && wake >= 0) {
    char byte = 1;
    ssize_t n = write(wake, &byte, 1);
    (void)n;
  }
  emela_tcp_connect_release(ctx);
  return NULL;
}

void emela_tcp_connect(void *registry, const char *host, int32_t port, em_task *task) {
  emela_tcp_registry *r = registry;
  if (r->released) {
    emela_tcp_complete(task, emela_tcp_failed("Foreign", emela_tcp_strdup("")));
    return;
  }
  emela_tcp_connect_ctx *ctx = emela_tcp_alloc(sizeof(emela_tcp_connect_ctx));
  ctx->registry = r;
  ctx->task = task;
  ctx->host = emela_tcp_strdup(host);
  ctx->port = (int)port;
  ctx->wake[0] = ctx->wake[1] = -1;
  ctx->fd = -1;
  ctx->refs = 2; /* runtime path + DNS thread */
  pthread_mutex_init(&ctx->lock, NULL);

  if (pipe(ctx->wake) != 0) {
    emela_tcp_outcome *o = emela_tcp_failed("TcpFailure", emela_tcp_strdup(strerror(errno)));
    pthread_mutex_destroy(&ctx->lock);
    free(ctx->host);
    free(ctx);
    emela_tcp_complete(task, o);
    return;
  }
  emela_tcp_set_nonblock(ctx->wake[0]);
  emela_tcp_set_nonblock(ctx->wake[1]);
  fcntl(ctx->wake[0], F_SETFD, FD_CLOEXEC);
  fcntl(ctx->wake[1], F_SETFD, FD_CLOEXEC);

  /* The pipe wait keeps the event loop from stalling while DNS runs on another thread
   * (`[ext.c-host]`). */
  em_on_readable(ctx->wake[0], task, emela_tcp_connect_on_dns, ctx);
  em_on_cancel(task, emela_tcp_connect_on_cancel, ctx);

  pthread_t thread;
  if (pthread_create(&thread, NULL, emela_tcp_dns_thread, ctx) != 0) {
    emela_tcp_outcome *o = emela_tcp_failed("TcpFailure", emela_tcp_strdup(strerror(errno)));
    /* No DNS thread: drop its ref, then finish (drops the runtime ref and completes). */
    emela_tcp_connect_release(ctx);
    emela_tcp_connect_finish(ctx, o);
    return;
  }
  pthread_detach(thread);
}

/* ---- Read / write / close ---- */

static void emela_tcp_read_finish(emela_tcp_conn *conn, em_task *task, emela_tcp_outcome *o) {
  conn->reading = false;
  emela_tcp_complete(task, o);
}

static void emela_tcp_read_on_readable(em_task *task, void *v) {
  emela_tcp_conn *conn = v;
  emela_tcp_outcome *broken = emela_tcp_broken(conn);
  if (broken != NULL) {
    emela_tcp_read_finish(conn, task, broken);
    return;
  }
  if (conn->closed) {
    emela_tcp_read_finish(conn, task, emela_tcp_failed("ConnectionClosed", emela_tcp_strdup("")));
    return;
  }
  int32_t max = conn->pending_max;
  if (max < 1) max = 1;
  uint8_t *buf = emela_tcp_alloc((size_t)max);
  ssize_t n;
  do {
    n = recv(conn->fd, buf, (size_t)max, 0);
  } while (n < 0 && errno == EINTR);
  if (n > 0) {
    emela_tcp_outcome *o = emela_tcp_ok();
    o->bytes = buf;
    o->bytes_len = (size_t)n;
    emela_tcp_read_finish(conn, task, o);
    return;
  }
  free(buf);
  if (n == 0) {
    conn->ended = true;
    emela_tcp_read_finish(conn, task, emela_tcp_failed("End", emela_tcp_strdup("")));
    return;
  }
  if (errno == EAGAIN || errno == EWOULDBLOCK) {
    em_on_readable(conn->fd, task, emela_tcp_read_on_readable, conn);
    return;
  }
  conn->err = errno;
  if (errno == ECONNRESET || errno == EPIPE || errno == ECONNABORTED) conn->lost = true;
  emela_tcp_read_finish(conn, task, emela_tcp_classify_errno(errno));
}

static void emela_tcp_read_on_cancel(em_task *task, void *v) {
  emela_tcp_conn *conn = v;
  emela_tcp_read_finish(conn, task, emela_tcp_failed("TcpFailure", emela_tcp_strdup("aborted")));
}

void emela_tcp_read(void *registry, void *connection, int32_t max, em_task *task) {
  emela_tcp_conn *conn = connection;
  if (emela_tcp_foreign(registry, conn)) {
    emela_tcp_complete(task, emela_tcp_failed("Foreign", emela_tcp_strdup("")));
    return;
  }
  if (conn->reading) {
    emela_tcp_complete(task, emela_tcp_failed("ReadBusy", emela_tcp_strdup("")));
    return;
  }
  conn->reading = true;
  emela_tcp_outcome *broken = emela_tcp_broken(conn);
  if (broken != NULL) {
    emela_tcp_read_finish(conn, task, broken);
    return;
  }
  if (conn->ended) {
    emela_tcp_read_finish(conn, task, emela_tcp_failed("End", emela_tcp_strdup("")));
    return;
  }
  conn->pending_max = max;
  em_on_cancel(task, emela_tcp_read_on_cancel, conn);
  emela_tcp_read_on_readable(task, conn);
}

typedef struct emela_tcp_write_ctx {
  emela_tcp_conn *conn;
  const uint8_t *data;
  size_t len;
  size_t off;
} emela_tcp_write_ctx;

static void emela_tcp_write_finish(emela_tcp_write_ctx *w, em_task *task, emela_tcp_outcome *o) {
  w->conn->writing = false;
  free(w);
  emela_tcp_complete(task, o);
}

static void emela_tcp_write_on_writable(em_task *task, void *v) {
  emela_tcp_write_ctx *w = v;
  emela_tcp_conn *conn = w->conn;
  emela_tcp_outcome *broken = emela_tcp_broken(conn);
  if (broken != NULL) {
    emela_tcp_write_finish(w, task, broken);
    return;
  }
  while (w->off < w->len) {
    ssize_t n;
    do {
      n = send(conn->fd, w->data + w->off, w->len - w->off, 0);
    } while (n < 0 && errno == EINTR);
    if (n > 0) {
      w->off += (size_t)n;
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      em_on_writable(conn->fd, task, emela_tcp_write_on_writable, w);
      return;
    }
    if (n < 0) {
      conn->err = errno;
      if (errno == ECONNRESET || errno == EPIPE || errno == ECONNABORTED) conn->lost = true;
      emela_tcp_write_finish(w, task, emela_tcp_classify_errno(errno));
      return;
    }
  }
  emela_tcp_write_finish(w, task, emela_tcp_ok());
}

static void emela_tcp_write_on_cancel(em_task *task, void *v) {
  emela_tcp_write_ctx *w = v;
  emela_tcp_write_finish(w, task, emela_tcp_failed("TcpFailure", emela_tcp_strdup("aborted")));
}

void emela_tcp_write(void *registry, void *connection, const uint8_t *data, size_t len,
                     em_task *task) {
  emela_tcp_conn *conn = connection;
  if (emela_tcp_foreign(registry, conn)) {
    emela_tcp_complete(task, emela_tcp_failed("Foreign", emela_tcp_strdup("")));
    return;
  }
  if (conn->writing) {
    emela_tcp_complete(task, emela_tcp_failed("WriteBusy", emela_tcp_strdup("")));
    return;
  }
  conn->writing = true;
  emela_tcp_outcome *broken = emela_tcp_broken(conn);
  if (broken != NULL) {
    conn->writing = false;
    emela_tcp_complete(task, broken);
    return;
  }
  if (len == 0) {
    conn->writing = false;
    emela_tcp_complete(task, emela_tcp_ok());
    return;
  }
  emela_tcp_write_ctx *w = emela_tcp_alloc(sizeof(emela_tcp_write_ctx));
  w->conn = conn;
  w->data = data;
  w->len = len;
  w->off = 0;
  em_on_cancel(task, emela_tcp_write_on_cancel, w);
  emela_tcp_write_on_writable(task, w);
}

void emela_tcp_close(void *registry, void *connection, em_task *task) {
  emela_tcp_conn *conn = connection;
  if (emela_tcp_foreign(registry, conn)) {
    emela_tcp_complete(task, emela_tcp_failed("Foreign", emela_tcp_strdup("")));
    return;
  }
  emela_tcp_shut(conn);
  emela_tcp_complete(task, emela_tcp_ok());
}
