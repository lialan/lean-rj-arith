# SPDX-License-Identifier: MIT
import sys
syms = [s.strip() for s in open(sys.argv[1]) if s.strip()]
with open(sys.argv[2], "w") as s:
    s.write(".intel_syntax noprefix\n.text\n")
    for i, n in enumerate(syms):
        s.write(f""".globl __wrap_{n}
.type __wrap_{n},@function
.p2align 4
__wrap_{n}:
  pop r11
  push rdi
  push rsi
  push rdx
  push rcx
  push r8
  push r9
  mov rsi, r11
  mov edx, {i}
  call rj_trace_enter
  pop r9
  pop r8
  pop rcx
  pop rdx
  pop rsi
  pop rdi
  call __real_{n}
  push rax
  push rax
  mov edi, eax
  call rj_trace_exit
  mov r11, rax
  pop rax
  pop rax
  push r11
  ret
.size __wrap_{n}, .-__wrap_{n}
""")
    s.write(".section .note.GNU-stack,\"\",@progbits\n")
with open(sys.argv[3], "w") as r:
    for n in syms:
        r.write(f"-Wl,--wrap={n}\n")
with open(sys.argv[4], "w") as c:
    c.write("extern const char *const rj_trace_names[] = {\n")
    for n in syms:
        c.write(f"  \"{n}\",\n")
    c.write("};\nextern const int rj_trace_count = %d;\n" % len(syms))
