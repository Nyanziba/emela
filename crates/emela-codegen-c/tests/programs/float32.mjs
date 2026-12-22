// The host side of `float32_external.emel` on JS. A Float32 is a number: Emela passes one that is
// a binary32 and rounds the one it gets back.
export const third = (x) => x / 3;
export const widen = (x) => x;
export const later = async (x) => x + 1e-12;
