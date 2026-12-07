# SPDX-License-Identifier: MIT
# Verify the 51x24-bit TRIG_PREOP chunks equal floor(2/pi * 2^1224).
import re, sys
src = open(sys.argv[1]).read()
body = src[src.index("constexpr uint32_t chunks[] = {"):]
body = body[:body.index("}")]
chunks = [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+)", body)]
assert len(chunks) == 51, len(chunks)
table = 0
for c in chunks:
    table = (table << 24) | c
P = 1224 + 64  # guard bits
def arctan_inv(x, one):
    total, term, n, sign = 0, one // x, 1, 1
    x2 = x * x
    while term:
        total += sign * (term // n)
        term //= x2; n += 2; sign = -sign
    return total
one = 1 << (P + 16)
pi = 4 * (4 * arctan_inv(5, one) - arctan_inv(239, one))  # pi * 2^(P+16)
two_over_pi = (2 * one * one) // pi                    # 2/pi * 2^(P+16)
ref = two_over_pi >> (P + 16 - 1224)
print("chunks:", len(chunks), "bits:", 24 * len(chunks))
print("match floor(2/pi*2^1224):", table == ref)
diff = table ^ ref
print("first differing bit from MSB:", None if not diff else 1224 - diff.bit_length())
