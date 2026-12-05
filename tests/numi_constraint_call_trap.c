// On macOS the independent helper must finish with these entry points disabled.
// A legacy compatible run is the positive control for dyld interposition.
#include <unistd.h>
static void forbidden_constraint_call(void) { _exit(86); }
#define TRAP(name)                                                            \
  extern void name(void);                                                     \
  __attribute__((used, section("__DATA,__interpose"))) static const struct {   \
    const void *replacement, *original;                                       \
  } trap_##name = {forbidden_constraint_call, name}
TRAP(mj_forward);
TRAP(mj_step);
TRAP(mj_fwdConstraint);
TRAP(mj_constraintUpdate);
TRAP(mj_constraintUpdate_impl);
TRAP(mj_RungeKutta);
