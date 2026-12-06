#ifndef SCRIPT_H
#define SCRIPT_H
#define NKEYS_S 53
enum { S_RUN, S_KEY, S_SHOT, S_ASCII, S_REGS, S_SCALE };
/* S_RUN: arg ms; S_KEY: arg key code, negative to release */
typedef struct { int kind, arg; char *text; } step_t;
int script_compile(const char *text);   /* 1 if OK, else see script_error */
const char *script_error(void);
void script_clear(void);
step_t *script_next(void);
step_t *script_peek(void);
int script_done(void);
int script_find_key(const char *name);
#endif
