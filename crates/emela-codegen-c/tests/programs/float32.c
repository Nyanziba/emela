/* The host side of `float32_external.emel` on C: a Float32 is a `float`. */
#include <stdint.h>

#include "emela.h"

float emela_test_third(float x) { return x / 3; }
double emela_test_widen(float x) { return x; }

/* Completes at once, with the value it was given (`[ext.c-host]`). */
void emela_test_later_float32(float x, em_task *task) { em_complete_float32(task, x); }
