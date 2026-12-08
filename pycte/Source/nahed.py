"""Coupling matrix of C. Nahed and J. de Lamare: strength of the cross-physics coupling at each step."""
import numpy as np

EPS = 1e-9
FILE = 'couplingMatrix.txt'


def blockPerturbations(rows, cols, vals, du, blockOf, k):
    n = len(du)
    w = np.asarray(vals, dtype=float) * du[cols]
    return np.bincount(rows * k + blockOf[cols], weights=w, minlength=n * k).reshape(n, k)


def phiMatrix(Y, blockOf, k, eps=EPS):
    own = Y[np.arange(len(blockOf)), blockOf]
    den = own + eps
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where((den != 0)[:, None], Y / den[:, None], 0.0)
    P = np.zeros((k, k))
    np.add.at(P, blockOf, ratio)
    P /= np.maximum(np.bincount(blockOf, minlength=k), 1)[:, None]
    np.fill_diagonal(P, 1.0)
    return P


def fdJacobian(residual, u, k, width=1, rel=1e-7):
    u = np.asarray(u, dtype=float)
    n = len(u)
    if n % k:
        raise ValueError(f"{n} unknowns are not a multiple of the {k} blocks")
    N = n // k
    node, block = np.arange(n) // k, np.arange(n) % k
    scale = np.array([np.max(np.abs(u[b::k]), initial=0.0) for b in range(k)])
    positive = scale[scale > 0]
    typical = float(np.median(positive)) if positive.size else 1.0
    floor = np.where(scale > 0, 1e-3 * scale, typical)
    step = rel * np.maximum(np.abs(u), floor[block])
    R0 = np.asarray(residual(u), dtype=float).ravel()
    period = 2 * width + 1
    rows, cols, vals = [], [], []
    for a in range(min(period, N)):
        for b in range(k):
            grp = np.flatnonzero((node % period == a) & (block == b))
            if len(grp) == 0:
                continue
            up = u.copy()
            up[grp] += step[grp]
            dR = np.asarray(residual(up), dtype=float).ravel() - R0
            for o in range(-width, width + 1):
                tgt = node[grp] + o
                ok = (tgt >= 0) & (tgt < N)
                c = np.repeat(grp[ok], k)
                r = (tgt[ok][:, None] * k + np.arange(k)[None, :]).ravel()
                v = dR[r] / step[c]
                nz = v != 0
                rows.append(r[nz])
                cols.append(c[nz])
                vals.append(v[nz])
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def checkJacobian(residual, u, du, rows, cols, vals, k, width=1):
    from scipy.sparse import csr_matrix
    u, du = np.asarray(u, dtype=float), np.asarray(du, dtype=float)
    n = len(u)
    Ja = csr_matrix((np.asarray(vals, dtype=float), (rows, cols)), shape=(n, n))
    fr, fc, fv = fdJacobian(residual, u, k, width)
    Jf = csr_matrix((fv, (fr, fc)), shape=(n, n))
    D = abs(Ja - Jf).max(axis=1).toarray().ravel()
    scale = np.maximum(abs(Ja).max(axis=1).toarray().ravel(), abs(Jf).max(axis=1).toarray().ravel())
    with np.errstate(divide='ignore', invalid='ignore'):
        jac = float(np.max(np.where(scale > 0, D / scale, 0.0)))
    R1, R0 = np.asarray(residual(u)).ravel(), np.asarray(residual(u - du)).ravel()
    dR = R1 - R0
    lin = float(np.max(np.abs(dR - Ja @ du)) / max(float(np.max(np.abs(dR))), 1e-300))
    blockOf = np.arange(n) % k
    Pa = couplingMatrix({'rows': rows, 'cols': cols, 'vals': vals, 'du': du, 'blockOf': blockOf}, k)
    Pf = couplingMatrix({'rows': fr, 'cols': fc, 'vals': fv, 'du': du, 'blockOf': blockOf}, k)
    phi = None if Pa is None or Pf is None else float(np.max(np.abs(Pa - Pf)))
    return {'jac': jac, 'lin': lin, 'phi': phi, 'res': float(np.max(np.abs(R1))), 'dres': float(np.max(np.abs(dR)))}


def couplingMatrix(data, k, eps=EPS):
    du = np.asarray(data['du'], dtype=float)
    if data['vals'] is None or not np.any(du):
        return None
    return phiMatrix(blockPerturbations(data['rows'], data['cols'], data['vals'], du, data['blockOf'], k),
                     data['blockOf'], k, eps)


class CouplingMonitor:
    def __init__(self, path=FILE, eps=EPS):
        self.names, self.Phi, self.history, self.steps = None, None, [], 0
        self.path = path
        self.eps = float(eps)
        if path:
            open(path, 'w', encoding='utf-8').close()

    def initial(self, names):
        names = list(names)
        if names != self.names:
            self.names, self.Phi = names, None
            if self.path:
                k = len(names)
                head = ['t_s', 'h_s'] + [f"Phi({names[i]},{names[j]})" for i in range(k) for j in range(k) if i != j]
                with open(self.path, 'a', encoding='utf-8') as f:
                    f.write('\t'.join(head) + '\n')

    def afterStep(self, data, t=None, h=None):
        self.steps += 1
        P = couplingMatrix(data, len(self.names), self.eps)
        if P is None:
            return None
        self.Phi = P
        self.history.append((t, h, P))
        if self.path:
            k = len(P)
            vals = [P[i, j] for i in range(k) for j in range(k) if i != j]
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write('\t'.join(f"{v:.6g}" for v in [t if t is not None else np.nan, h if h is not None else np.nan]
                                  + vals) + '\n')
        return P

    def strongest(self):
        if self.Phi is None:
            return None
        A = np.abs(self.Phi)
        np.fill_diagonal(A, 0.0)
        i, j = np.unravel_index(int(np.argmax(A)), A.shape)
        return float(A[i, j]), self.names[i], self.names[j]

    def describe(self):
        s = self.strongest()
        return 'no coupling matrix yet' if s is None else f"max |Phi| = {s[0]:.3g} ({s[1]} perturbed by {s[2]})"


def readCouplingMatrix(path=FILE):
    sections, names, rows = [], None, []
    with open(path, encoding='utf-8') as f:
        for line in f:
            cells = line.rstrip('\n').split('\t')
            if not cells or cells == ['']:
                continue
            if cells[0] == 't_s':
                if names is not None:
                    sections.append((names, rows))
                pairs = [c[4:-1].split(',') for c in cells[2:]]
                names = list(dict.fromkeys([p[0] for p in pairs] + [p[1] for p in pairs]))
                order = {n: i for i, n in enumerate(names)}
                index = [(order[a], order[b]) for a, b in pairs]
                rows = []
            else:
                rows.append([float(x) for x in cells])
    if names is None:
        raise ValueError(f"{path} : no header (t_s, h_s, Phi(i,j) ...)")
    sections.append((names, rows))
    names = sections[-1][0]
    rows = [r for nm, rs in sections if nm == names for r in rs]
    k = len(names)
    A = np.array(rows, dtype=float).reshape(len(rows), 2 + k * (k - 1))
    Phi = np.zeros((len(rows), k, k))
    for col, (i, j) in enumerate(index):
        Phi[:, i, j] = A[:, 2 + col]
    Phi[:, np.arange(k), np.arange(k)] = 1.0
    return names, A[:, 0], A[:, 1], Phi


TIME_UNITS = {'s': 1.0, 'min': 60.0, 'h': 3600.0, 'd': 86400.0, 'y': 365.25 * 86400.0}

COLOURS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']


def plotCouplingMatrix(path=FILE, out=None, timeUnit='s', blocks=None, logTime=False, ylim=None):
    import matplotlib
    if out is not None:
        matplotlib.use('Agg', force=False)
    import matplotlib.pyplot as plt
    names, t, h, Phi = readCouplingMatrix(path)
    k = len(names)
    x = t / TIME_UNITS[timeUnit]
    A = np.abs(Phi)
    shown = [names.index(b) for b in blocks] if blocks else list(range(k))
    off = A.copy()
    off[:, np.arange(k), np.arange(k)] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        strength = np.nanmedian(np.where(off > 0, off, np.nan), axis=(0, 1))
    strength = np.nan_to_num(strength, nan=0.0)
    coloured = sorted(np.argsort(-strength, kind='stable')[:len(COLOURS)]) if k > len(COLOURS) else list(range(k))
    colourOf = {j: COLOURS[n] for n, j in enumerate(coloured)}
    nCol = min(3, len(shown))
    nRow = -(-len(shown) // nCol)
    fig, axes = plt.subplots(nRow, nCol, figsize=(4.2 * nCol, 3.0 * nRow), sharex=True, sharey=True, squeeze=False)
    if ylim is None:
        positive = off[off > 0]
        lo, hi = (np.quantile(positive, 0.01), np.quantile(positive, 0.99)) if positive.size else (1e-3, 1e1)
        ylim = (min(lo, 0.1) / 3, max(hi, 10.0) * 3)
    for ax, i in zip(axes.flat, shown):
        others = [j for j in range(k) if j != i and j not in colourOf]
        drawn = 0
        for j in range(k):
            if j == i or j not in colourOf or not np.any(A[:, i, j] > 0):
                continue
            y = np.where(A[:, i, j] > 0, A[:, i, j], np.nan)
            ax.plot(x, y, color=colourOf[j], lw=1.5, label=names[j])
            drawn += 1
        if others:
            y = np.max(A[:, i, others], axis=1)
            if np.any(y > 0):
                ax.plot(x, np.where(y > 0, y, np.nan), color='#a3a29b', lw=1.2, label='others (max)')
                drawn += 1
        if not drawn:
            ax.text(0.5, 0.5, 'Φ = 0 at every step', transform=ax.transAxes, ha='center', va='center',
                    color='#52514e', fontsize=9)
        ax.axhline(1.0, color='#52514e', lw=1.0, ls='--')
        ax.set_yscale('log')
        if logTime:
            ax.set_xscale('log')
        ax.set_ylim(*ylim)
        ax.set_title(f"{names[i]} perturbed by", fontsize=10, loc='left', color='#0b0b0b')
        ax.grid(True, which='major', color='#e4e3df', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors='#52514e', labelsize=8)
        if drawn:
            ax.legend(fontsize=8, frameon=False, loc='best')
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(f"time ({timeUnit})", color='#52514e', fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('|Φ_ij|', color='#52514e', fontsize=9)
    fig.suptitle("Coupling strengths (Nahed & de Lamare 2025) — strong above the dashed line |Φ| = 1",
                 fontsize=11, x=0.01, ha='left', color='#0b0b0b')
    fig.tight_layout()
    if out is not None:
        fig.savefig(out, dpi=150)
        plt.close(fig)
    else:
        plt.show()
    return fig


def monitorFor(centralDict):
    if not centralDict.get('nahed'):
        return None
    eps = centralDict.get('nahedEpsilon')
    eps = EPS if eps is None else float(eps)
    monitor = centralDict.get('nahedMonitor')
    if monitor is None:
        monitor = CouplingMonitor(eps=eps)
        centralDict['nahedMonitor'] = monitor
    monitor.eps = eps
    return monitor
