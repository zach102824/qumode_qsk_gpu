"""Build the six-page derivation after running verify_ansatz.py.

Requires numpy and matplotlib. Set PYTHONPATH to an existing matplotlib
installation if it is not installed in the active interpreter.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/qsk_explain_matplotlib')
from pathlib import Path
import json
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent
result = json.loads((OUT/'verification_results.json').read_text())
assert result['verdict'] == 'PASS'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'mathtext.fontset': 'dejavusans'})
pages = []

class Page:
    def __init__(self, title, subtitle):
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
        pages.append(self.fig)
        self.fig.text(.075, .947, title, size=20, weight='bold', color='#16324f')
        self.fig.text(.075, .915, subtitle, size=10, color='#576575')
        self.fig.text(.075, .038, 'Nov3 ansatz | repository derivation | 13 November 2026', size=8, color='#576575')
        self.fig.text(.91, .038, str(len(pages)), size=9)
        self.y = .873

    def prose(self, s):
        lines = textwrap.wrap(s, width=92)
        self.fig.text(.075, self.y, '\n'.join(lines), va='top', size=10.5, linespacing=1.4)
        self.y -= .0185*len(lines) + .012

    def heading(self, s):
        self.fig.text(.075, self.y, s, va='top', size=12, weight='bold', color='#16324f')
        self.y -= .033

    def eq(self, s, size=14):
        self.fig.text(.09, self.y, '$'+s+'$', va='top', size=size)
        self.y -= .056

    def finish(self):
        if self.y < .07:
            raise RuntimeError(f'Page {len(pages)} overflows: y={self.y}')

p = Page('The Nov3 ansatz, in Pauli operators', '1 / Basis, state preparation, and the exact layer order')
p.prose('This note derives the algorithm implemented in this repository. The stored state uses the computational Z basis. A global Hadamard change of coordinates gives the X-basis description: an XX cost gate followed by a diagonal bare SNAP gate. These are exactly equivalent descriptions of the same state.')
p.heading('Fix the basis before naming the gates')
p.eq(r'W=H^{\otimes N}=W^\dagger=W^{-1},\qquad WZ_iW=X_i')
p.eq(r'|\widetilde\psi\rangle=W|\psi\rangle,\qquad \widetilde O=WOW')
p.prose('The entries of the rotated vector are amplitudes in the original X eigenbasis. In rotated coordinates, Z is diagonal and X flips a coordinate bit. Thus original physical Z maps to coordinate X, and original physical X maps to coordinate Z. Bit i is (s >> i) & 1; bit 0 is the rightmost tensor factor.')
p.eq(r'|\psi_0\rangle=|+\rangle^{\otimes N},\qquad |\widetilde\psi_0\rangle=|0\rangle^{\otimes N}')
p.heading('One layer, in the two coordinate systems')
p.eq(r'U_\ell=W S_\ell^Z W C_Z=S_\ell^X C_Z')
p.eq(r'\widetilde U_\ell=WU_\ell W=S_\ell^Z C_X,\qquad C_X=WC_ZW')
p.prose('Products act right to left. The code first applies C_Z, then W, then S_Z, then W. After rotating the entire description, the layer first applies C_X, then S_Z. The superscript on S denotes the Pauli axis in its generator; it is not a power.')
p.eq(r'|\widetilde\psi_L\rangle=(S_L^Z C_X)\cdots(S_1^Z C_X)|0\rangle^{\otimes N}')
p.prose('The same three cost parameters are shared by every layer; each layer has three independent shell parameters. Total parameter count: 3 + 3L. The next pages define every term in this expression.')
p.finish()

p = Page('The J, K, and M cost generator', '2 / Matrix construction, normalization, and two-body interactions')
p.prose('Let N = 3G. The fixed triplets are C_a = {a, a+G, a+2G}, with a = 0,...,G−1. J is real symmetric with zero diagonal; its upper-triangle entries are drawn independently from a Gaussian with variance 1/N.')
p.eq(r'K^{(0)}_{ij}=\sum_{k=0}^{N-1}J_{ik}J_{kj}\ (i\ne j),\qquad K^{(0)}_{ii}=0', 13)
p.prose('For two distinct groups C_a and C_b, every entry in their 3 by 3 cross block of M receives the average of the nine J entries. Within-group blocks, including the diagonal, are zero.')
p.eq(r'\mu_{ab}=\frac{1}{9}\sum_{u\in C_a}\sum_{v\in C_b}J_{uv},\qquad M^{(0)}_{ij}=\mu_{ab}\quad(i\in C_a,j\in C_b)', 12)
p.eq(r'r(A)=\sqrt{\frac{2}{N(N-1)}\sum_{i<j}A_{ij}^2},\quad K=\frac{r(J)}{r(K^{(0)})}K^{(0)},\quad M=\frac{r(J)}{r(M^{(0)})}M^{(0)}', 12)
p.prose('A zero-norm template is left zero. J itself is unchanged. For N = 3 there is only one group, so M = 0. The normalization is over all upper-triangle pairs, including zero entries.')
p.eq(r'A=J+\alpha_1K+\alpha_2M,\qquad C_P=\exp\!\left[-i\gamma_0\sum_{i<j} A_{ij}P_iP_j\right],\quad P=X,Z', 12)
p.heading('Why this is exactly the phase in the code')
p.prose('On computational bit string s, Z_i has eigenvalue z_i = (−1)^{s_i}. The diagonal builder returns d_A(s) = sum over i<j of A_ij z_i z_j. Exponentiating gives the elementwise phase used in Model.state. Conjugating by W replaces every Z_i Z_j by X_i X_j; conjugation commutes with the exponential by its power series.')
p.prose('All pair terms along one Pauli axis commute, even when pairs share a spin. Therefore the exponential also factors exactly into pair gates; there is no Trotter approximation. The sum is over i<j, so no extra factor of 1/2 belongs in that sum.')
p.heading('A matrix square is not a squared Hamiltonian')
p.prose('K is the off-diagonal part of the N by N matrix product J @ J, then rescaled. It still multiplies two-body Pauli strings. It is not [sum J_ij P_i P_j] squared, which would generally include identity, two-body, and four-body operators. M is also a two-body template, not a three-body interaction.')
p.finish()

p = Page('Bare SNAP: the exact Z-string proof', '3 / From Hamming-weight shells to I, Z, ZZ, and ZZZ')
p.prose('For a group C = {a,b,c}, define the occupation projector n_i = (I−Z_i)/2 and k_C = n_a+n_b+n_c. The code assigns the phase exp(−i f_l(k)) to a group of Hamming weight k. The same three parameters are used in every group of a layer.')
p.eq(r'f_\ell(k)=b_{\ell1}k+b_{\ell2}\binom{k}{2}+b_{\ell3}\binom{k}{3},\qquad S_\ell^Z=e^{-i F_\ell^Z}', 13)
p.eq(r'F_\ell^Z=\sum_C\left[b_{\ell1}\sum_{i\in C}n_i+b_{\ell2}\sum_{i<j\in C}n_in_j+b_{\ell3}\prod_{i\in C}n_i\right]', 12)
p.prose('Proof of the shell identity: the commuting n_i have eigenvalues 0 or 1. On a bit string with k occupied bits, exactly choose(k,r) products of r distinct occupations equal 1. Since all bit strings form a basis, this proves the operator identity, not merely an expectation-value relation.')
p.heading('Expand each occupation projector')
p.eq(r'\sum_{i\in C}n_i=\frac{3}{2}I-\frac{1}{2}(Z_a+Z_b+Z_c)', 13)
p.eq(r'\sum_{i<j\in C}n_in_j=\frac{3}{4}I-\frac{1}{2}(Z_a+Z_b+Z_c)+\frac{1}{4}(Z_aZ_b+Z_aZ_c+Z_bZ_c)', 11.5)
p.eq(r'n_an_bn_c=\frac{1}{8}[I-Z_a-Z_b-Z_c+Z_aZ_b+Z_aZ_c+Z_bZ_c-Z_aZ_bZ_c]', 11.5)
p.heading('Collecting the terms gives the requested expression')
p.eq(r'F_\ell^Z=G c_{\ell0}I+c_{\ell1}\sum_i Z_i+c_{\ell2}\sum_C\sum_{i<j\in C}Z_iZ_j+c_{\ell3}\sum_C\prod_{i\in C}Z_i', 11.5)
p.eq(r'c_0=\frac{3b_1}{2}+\frac{3b_2}{4}+\frac{b_3}{8},\qquad c_1=-\frac{b_1}{2}-\frac{b_2}{2}-\frac{b_3}{8}', 13)
p.eq(r'c_2=\frac{b_2}{4}+\frac{b_3}{8},\qquad c_3=-\frac{b_3}{8}', 14)
p.prose('Layer subscripts were suppressed in the last two lines. Thus the answer is I + Z + ZZ + ZZZ with the coefficients above. ZZ and ZZZ occur only inside the fixed triplets. The identity produces a global phase; retaining it is necessary for exact complex-vector equality with the code.')
p.finish()

p = Page('The complete algorithm and objective', '4 / A single explicit expression in X-basis coordinates')
p.prose('Define T1 = sum_i Z_i, T2 = sum_C sum_{i<j in C} Z_i Z_j, and T3 = sum_C product_{i in C} Z_i. Combining the previous pages yields the full state, including the global phase:')
p.eq(r'|\widetilde\psi_L\rangle=e^{-iG\sum_{\ell=1}^L c_{\ell0}}\left[\prod_{\ell=L}^{1}\left(e^{-i(c_{\ell1}T_1+c_{\ell2}T_2+c_{\ell3}T_3)}C_X\right)\right]|0\rangle^{\otimes N}', 12)
p.eq(r'C_X=\exp\!\left[-i\gamma_0\sum_{i<j}(J_{ij}+\alpha_1K_{ij}+\alpha_2M_{ij})X_iX_j\right]', 14)
p.prose('Layer 1 acts first. The cost uses XX pairs across the coupling graph. SNAP uses diagonal Z, ZZ, ZZZ within triplets. To return to stored coordinates, exchange X and Z and start in all-plus.')
p.heading('The variational gate is not the target Hamiltonian')
p.eq(r'H_{\rm target}=\sum_{i<j}J_{ij}Z_iZ_j-B\sum_i X_i')
p.eq(r'\widetilde H_{\rm target}=\sum_{i<j}J_{ij}X_iX_j-B\sum_i Z_i')
p.eq(r'E(\theta)=\langle\psi_L|H_{\rm target}|\psi_L\rangle=\langle\widetilde\psi_L|\widetilde H_{\rm target}|\widetilde\psi_L\rangle', 13)
p.prose('K and M enter the circuit, not the target Hamiltonian. B enters the objective, not the cost phase; the campaign chooses it at a per-instance ground-state entropy peak. Optimization varies the 3 + 3L parameters to minimize E.')
p.heading('Relations to simpler circuits')
p.prose('With alpha_1 = alpha_2 = b_l2 = b_l3 = 0, the stored-basis mixer is exp(+i b_l1 sum X_i / 2) up to a global phase. It matches the QAOA mixer at beta_l = −b_l1/2. Nov3 shares gamma_0 across layers; QAOA permits separate gammas.')
p.prose('The coefficient map is invertible: b3 = −8c3, b2 = 4c2+4c3, b1 = −2c1−4c2−2c3. Thus all three orders are independently tunable, with shared coefficients across groups.')
p.heading('Generator versus unitary')
p.prose('The SNAP generator has no cross-group terms. Its exponential factors across groups, but expanding that unitary as a Pauli sum can yield strings of weight N. The three-body statement applies to the generator.')
p.finish()

p = Page('What “SNAP” means here', '5 / A worked triplet and the distinction from an arbitrary diagonal gate')
p.heading('An explicit example checks the signs and constants')
p.prose('Take (b1,b2,b3) = (0.37, −0.28, 0.61). The four shell phases in the exponent are f(0) = 0, f(1) = 0.37, f(2) = 0.46, and f(3) = 0.88. These are generator eigenvalues in radians; the gate eigenvalues are exp(−i f(k)).')
p.eq(r'(c_0,c_1,c_2,c_3)=(0.42125,-0.12125,0.00625,-0.07625)', 13)
p.eq(r'F_C=0.42125I-0.12125(Z_a+Z_b+Z_c)', 14)
p.eq(r'\quad+0.00625(Z_aZ_b+Z_aZ_c+Z_bZ_c)-0.07625Z_aZ_bZ_c', 12)
p.prose('Substituting all Z values +1 (state 000) gives 0; all Z values −1 (state 111) gives 0.88. The six other states give 0.37 or 0.46 according to Hamming weight.')
p.heading('Arbitrary diagonal phases need not stop at ZZZ')
p.prose('For any real diagonal generator on N encoded qubits, let theta(s) be its chosen phase value at bit string s. The exact Pauli expansion is the Boolean Fourier (Walsh) transform:')
p.eq(r'F=\sum_{A\subseteq\{0,\ldots,N-1\}}\widehat\theta_A Z_A,\qquad Z_A=\prod_{i\in A}Z_i', 13)
p.eq(r'\widehat\theta_A=2^{-N}\sum_{s\in\{0,1\}^N}\theta(s)(-1)^{\sum_{i\in A}s_i}', 13)
p.prose('Proof: the diagonal strings are orthogonal under the trace, Tr(Z_A Z_B) = 2^N delta_AB. Taking the trace against Z_A gives the coefficient above. Arbitrary theta can require strings of every weight up to N. Phase values are defined modulo 2 pi at the unitary level; a chosen real generator fixes a representative.')
p.prose('This repository uses a restricted shell-phase family: a sum of identical functions of each triplet’s Hamming weight. Since a triplet has only three bits, the expansion stops at weight three inside that group. It does not supply independent phases for all 2^N encoded states. Nor is k the integer binary label of a whole oscillator level; here k is a local popcount.')
p.heading('For N = 6, the grouping is concrete')
p.prose('The groups are {0,2,4} and {1,3,5}. T2 contains Z0Z2, Z0Z4, Z2Z4, Z1Z3, Z1Z5, Z3Z5. T3 contains Z0Z2Z4 and Z1Z3Z5. Cross-group pairs such as Z0Z1 do not appear in the bare SNAP generator, although the J/K/M cost templates can couple those spins along the X axis in the rotated description.')
p.finish()

p = Page('Numerical verification and source map', '6 / Reproducible tests against the saved implementation')
p.prose('verify_ansatz.py constructs Pauli matrices by Kronecker products and exponentiates the resulting dense generators with scipy.linalg.expm. It reconstructs K and M using scalar sums, then compares them to the GPU module’s host builder and to the frozen CPU oracle. No derivation is accepted solely because two copies of the phase formula agree.')
p.heading('Checks executed')
p.prose('Twelve full-circuit cases cover N = 3 and 6, two disorder seeds per size, and depths L = 1, 2, 3 with deterministic random parameters. Checks include every triplet eigenvalue, all eight Walsh coefficients, normalized templates, shell and cost diagonals, entire layer matrices, basis-transformed states, energies, and state norms. Zero templates are also checked; N = 3 exercises M = 0.')
p.prose('Full-layer matrix comparisons test arbitrary inputs, not only the initial state. State comparisons retain the identity phase and therefore compare complex amplitudes directly, without aligning an arbitrary global phase. GPU host construction is checked, but this script does not execute CUDA kernels.')
p.heading('Measured maximum absolute discrepancies')
e = result['max_absolute_errors']
for label, keys in [
    ('Template matrices and diagonals', [k for k in e if 'template' in k or 'diagonal' in k]),
    ('Shell generator and Walsh coefficients', ['CPU_shell_generator','GPU_host_shell_generator','Walsh_Pauli_coefficients','triplet_all_8_eigenvalues']),
    ('Full layer matrices, both bases', ['full_layer_matrix','rotated_full_layer_matrix']),
    ('Full states, both bases', ['full_state_CPU','full_state_rotated']),
    ('Energy, both bases', ['energy_CPU','energy_rotated'])]:
    p.prose(f'{label}: {max(e[k] for k in keys):.3e}')
p.prose(f"Verdict: {result['verdict']}. Assertion tolerance: {result['tolerance']:.1e}. These are small-system numerical checks of the analytic identities, not claims about variational performance or large-system GPU accuracy.")
p.heading('Run and rebuild from the repository root')
p.prose('.venv/bin/python archive/nov3_ansatz/verify_ansatz.py\n')
p.prose('.venv/bin/python archive/nov3_ansatz/build_pdf.py (requires matplotlib; see README.md). Full results and source SHA-256 hashes are saved in verification_results.json.')
p.heading('Implementation references')
p.prose('cpu_oracle/src/hamiltonian.py: Model.__init__, Model.state, Model.energy. cpu_oracle/src/kernels_numba.py: zz_diag and shell_ops. src/qumode_qsk_gpu/model.py: build_diags and Model._state_nov3. src/qumode_qsk_gpu/kernels.py: zz_diag_host and shell_ops_host. The derivation uses these local sources; no external physics assumptions are required.')
p.finish()

with PdfPages(OUT/'ansatz_explained.pdf', metadata={'Title':'Nov3 ansatz: exact Pauli expression and verification', 'Author':'Repository derivation'}) as pdf:
    for fig in pages:
        pdf.savefig(fig)
for number in (3, 4):
    pages[number-1].savefig(OUT/f'preview_page_{number}.png', dpi=120)
plt.close('all')
print(f'Wrote {len(pages)} pages: {OUT / "ansatz_explained.pdf"}')
