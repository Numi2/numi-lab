#pragma once
#ifdef __APPLE__
#include <fcntl.h>
#include <sys/mman.h>

// Swift cannot import the variadic shm_open declaration on Darwin.
static inline int numi_create_model_memory(const char *name) {
    return shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
}
#endif
