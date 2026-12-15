"""Python port of tt-metal bmm_op_utils::get_large_matmul_params / get_core_range (matmul_common/bmm_op.hpp)."""
SUB = [(4, 2), (2, 4), (8, 1), (1, 8), (7, 1), (1, 7), (3, 2), (2, 3), (6, 1), (1, 6), (5, 1), (1, 5), (2, 2), (4, 1), (1, 4), (3, 1), (1, 3), (2, 1), (1, 2), (1, 1)]
def primes(n):
    i, f = 2, []
    while i * i <= n:
        if n % i: i += 1
        else: n //= i; f.append(i)
    if n > 1: f.append(n)
    return f
def products(f):
    if not f: return [1]
    p = []
    for x in f:
        new = [] if x in p else [x]
        new += [x * q for q in p if x * q not in p]
        p += new
    return sorted(p)
def maxdim(b, w):
    o = (400 - 2 * w * b) // (2 * w + b)
    return o if o > 0 else 0
def params(Mt, Nt, ny, nx, w=2):
    Nf, Mf = primes(Nt), primes(Mt); Npm = Mpm = 1
    Nf2 = [];  [Nf2.append(e) if e <= nx else None for e in Nf]; Npm = 1
    for e in Nf:
        if e > nx: Npm *= e
    for e in Mf:
        if e > ny: Mpm *= e
    Nf, Mf = [e for e in Nf if e <= nx], [e for e in Mf if e <= ny]
    if Npm > maxdim(Mpm, w): return (0, 0, 0, 0)
    def sub(M, N):
        for h, ww in SUB:
            if M % h == 0 and N % ww == 0: return (M, N, h, ww)
        return None
    if Mpm > 1:
        Npc = Npm
        for e in products(Nf):
            if e * Npm <= maxdim(Mpm, w): Npc = e * Npm
            else: break
        if Mt // Mpm > ny or Nt // Npc > nx: return (0, 0, 0, 0)
        return sub(Mpm, Npc) or (0, 0, 0, 0)
    if Npm > 1:
        Mpc = Mpm
        for e in products(Mf):
            if e * Mpm <= maxdim(Npm, w): Mpc = e * Mpm
            else: break
        if Mt // Mpc > ny or Nt // Npm > nx: return (0, 0, 0, 0)
        return sub(Mpc, Npm) or (0, 0, 0, 0)
    Mpc = 1
    for Npc in products(Nf):
        for e in products(Mf):
            if e <= maxdim(Npc, w): Mpc = e
        if Mt // Mpc > ny or Nt // Npc > nx: continue
        r = sub(Mpc, Npc)
        if r: return r
    return (0, 0, 0, 0)
def grid(Mt, Nt, ny=7, nx=8):
    pM, pN, h, w = params(Mt, Nt, ny, nx)
    if pM == 0: return None
    rows, cols = Mt // pM, Nt // pN
    if (rows == 1 and cols == 1) or rows > ny or cols > nx: return None
    return dict(pM=pM, pN=pN, sh=h, sw=w, rows=rows, cols=cols, n=rows * cols)
if __name__ == "__main__":
    print(grid(112, 96))
    found = {}
    for Mt in range(2, 113):
        for Nt in range(2, 129):
            g = grid(Mt, Nt)
            if g and g["rows"] >= 2 and g["cols"] >= 2:
                key = (g["rows"], g["cols"]); sc = g["pM"] * g["pN"]
                if key not in found or sc > found[key][2]["pM"] * found[key][2]["pN"]: found[key] = (Mt, Nt, g)
    for k in sorted(found, key=lambda k: k[0] * k[1]):
        Mt, Nt, g = found[k]; print(k, k[0] * k[1], "Mt", Mt, "Nt", Nt, g)
