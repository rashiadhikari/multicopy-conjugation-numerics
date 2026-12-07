# Numerical formulation in the natural IP:OF order

This document defines the mathematical problems implemented by `schur_data.py`, `coherent_models.py`, and `full_models.py`. Choi operators are unnormalized. The task is the deterministic parallel transformation

\[
U^{\otimes k}\longmapsto\overline U^{\otimes\ell},\qquad U\in SU(d),
\]

with global comb coordinates \(IPOF\), \(N=k+\ell\), and target dimension \(D=d^\ell\). All indices in saved files are zero-based.

## 1. A single real split basis

Write \(m_\lambda=\dim\mathcal U_\lambda^{(d)}\) and \(f^\lambda=\dim\mathcal S_\lambda\). Each size-\(N\) sector has the subgroup decomposition

\[
\mathcal S_\lambda\!\downarrow_{S_k\times S_\ell}
\simeq\bigoplus_{\alpha\vdash_d k,\,\beta\vdash_d\ell}
\mathcal S_\alpha\otimes\mathcal S_\beta
\otimes\mathbb C^{c_{\alpha\beta}^{\lambda}}.
\]

Use labels \(j=(\alpha,u;\beta,a;r)\), where \(0\le u<f^\alpha\), \(0\le a<f^\beta\), and \(0\le r<c_{\alpha\beta}^{\lambda}\). The code enumerates labels in the order \((\alpha,\beta,r,a,u)\), while each label is recorded with fields \((\alpha,u,\beta,a,r)\). Consequently, a fixed \((\alpha,\beta,a,r)\) group lists the indices \(j_u\) in increasing \(u\).

Choose the same real matrix units on the paired factors:

\[
E^\lambda_{jj'}=I_{\mathcal U_\lambda}\otimes|j\rangle\langle j'|,
\qquad
\operatorname{Tr}E^\lambda_{jj'}=m_\lambda\delta_{jj'}.
\]

The first copy acts on \(IP\), the second on \(OF\), under \(I\leftrightarrow O\), \(P\leftrightarrow F\). There is no separate right-hand matrix-unit family. Real coefficient matrices suffice for the optimum because the problem has real data: averaging a Hermitian feasible solution with its complex conjugate preserves positivity, constraints, and objective.

The performance operator is

\[
\Omega=\frac1{D^2}\sum_\lambda\frac1{m_\lambda}
\sum_{j,j'}(E^\lambda_{jj'})_{IP}\otimes(E^\lambda_{jj'})_{OF}.
\tag{1}
\]

For \(j=(\alpha,u;\beta,a;r)\), \(j'=(\alpha',v;\beta',b;s)\), the two partial traces are

\[
\operatorname{Tr}_F(E^\lambda_{jj'})_{OF}
=\delta_{\alpha\alpha'}\delta_{\beta\beta'}\delta_{ab}\delta_{rs}
\frac{m_\lambda}{m_\alpha}(E^\alpha_{uv})_O,
\tag{2}
\]

\[
\operatorname{Tr}_I(E^\lambda_{jj'})_{IP}
=\delta_{\alpha\alpha'}\delta_{\beta\beta'}\delta_{uv}\delta_{rs}
\frac{m_\lambda}{m_\beta}(E^\beta_{ab})_P.
\tag{3}
\]

Both formulas refer to this same split basis. They are not two ordinary Young-prefix trace rules applied to the same indices.

## 2. Coherent primal: all sectors or a restricted sector

For \(G^\lambda\succeq0\), set

\[
R(G)=\sum_{\lambda,j,j'}G^\lambda_{jj'}
(E^\lambda_{jj'})_{IP}\otimes(E^\lambda_{jj'})_{OF}.
\]

At fixed \((\alpha,\beta,a,r)\), write \(j_u=(\alpha,u;\beta,a;r)\). The coefficient matrix of \(\operatorname{Tr}_F R\) on the \((\lambda,\alpha)\) block is

\[
\mathsf B_{\lambda,\alpha}(G)
=\frac{m_\lambda}{m_\alpha}
\sum_{\beta,a,r}\sum_{u,v}G_{j_u j_v}
|j_u,u\rangle\langle j_v,v|.
\tag{4}
\]

It has size \(f^\lambda f^\alpha\). For a general auxiliary multiplicity matrix \(A^\lambda\), let \(j_{ua}=(\alpha,u;\beta,a;r)\) within the summand being used. Its target trace map is

\[
\mathsf C_{\lambda,\beta}(A)
=\frac{m_\lambda}{m_\beta}
\sum_{\alpha,r,u}\sum_{a,b}A_{j_{ua}j_{ub}}|a\rangle\langle b|.
\tag{5}
\]

For an active set \(\mathcal L\), the implemented SDP is

\[
\begin{aligned}
\text{maximize}\quad&
\frac1{D^2}\sum_{\lambda\in\mathcal L}m_\lambda
\mathbf1^T G^\lambda\mathbf1,\\
\text{subject to}\quad& G^\lambda\succeq0,\quad A^\lambda\succeq0,\\
& A^\lambda\otimes I_{f^\alpha}-\mathsf B_{\lambda,\alpha}(G^\lambda)\succeq0
\quad(\lambda\in\mathcal L,\ \alpha\vdash_d k),\\
& I_{f^\beta}-\sum_{\lambda\in\mathcal L}
\mathsf C_{\lambda,\beta}(A^\lambda)\succeq0
\quad(\beta\vdash_d\ell).
\end{aligned}
\tag{6}
\]

`all` takes every size-\(N\) sector. `wrapped` takes only

\[
\lambda_{\rm wrap}=((q+1)^b,q^{d-b}),\qquad N=qd+b,\quad0\le b<d,
\]

omitting zero rows. A restricted-sector optimum is a lower bound on the global optimum. Its equality with the all-sector optimum must be checked case by case. Inactive \(G\) and \(A\) can be set to zero without restricting the active feasible set.

Equation (6) describes a probabilistic scored operator. For a feasible pair, define physical deficits

\[
\Delta_1=A_{IP}\otimes I_O-\operatorname{Tr}_F R,\qquad
\Delta_2=I_P-\operatorname{Tr}_I A_{IP}.
\]

One deterministic completion is

\[
S=R+\Delta_1\otimes\frac{I_F}{D}
+\left(\frac{I_I}{d^k}\otimes\Delta_2\right)\otimes I_O\otimes\frac{I_F}{D}.
\tag{7}
\]

Its score is at least the score of \(R\). The revised Section 11 exactness theorem identifies the all-sector optimum of (6) with the deterministic optimum. This theorem is not needed to formulate or solve the independent full primal and dual below. For an arbitrary feasible or restricted-sector solution, do not assume that completion adds zero fidelity.

## 3. Unrestricted full covariant primal

For every ordered pair \((\lambda,\mu)\), retain an unrestricted real symmetric matrix \(X^{\lambda,\mu}\succeq0\) of size \(f^\lambda f^\mu\):

\[
S=\sum_{\lambda,\mu}\sum_{p,q,j,j'}
X^{\lambda,\mu}_{(p,j),(q,j')}
(E^\lambda_{pq})_{IP}\otimes(E^\mu_{jj'})_{OF}.
\]

The flattened index is \((p,j)\mapsto p f^\mu+j\). Define

\[
\mathsf T_{\lambda,\alpha}(X)
=\sum_\mu\frac{m_\mu}{m_\alpha}
\sum_{\beta,a,r}\sum_{p,q,u,v}
X^{\lambda,\mu}_{(p,j_u),(q,j_v)}|p,u\rangle\langle q,v|,
\tag{8}
\]

where \(j_u=(\alpha,u;\beta,a;r)\) is a label of sector \(\mu\). The full primal is

\[
\begin{aligned}
\text{maximize}\quad&\frac1{D^2}\sum_\lambda m_\lambda
\langle\Phi_\lambda|X^{\lambda,\lambda}|\Phi_\lambda\rangle,\\
\text{subject to}\quad& X^{\lambda,\mu}\succeq0,\quad A^\lambda\succeq0,\\
&\mathsf T_{\lambda,\alpha}(X)=A^\lambda\otimes I_{f^\alpha},\\
&\sum_\lambda\mathsf C_{\lambda,\beta}(A^\lambda)=I_{f^\beta},
\end{aligned}
\tag{9}
\]

with \(|\Phi_\lambda\rangle=\sum_{p=0}^{f^\lambda-1}|p,p\rangle\), unnormalized. Every \((\lambda,\mu)\) block is present, including \(\lambda\ne\mu\). The matrices \(A^\lambda\) are general positive matrices, not a diagonal ansatz.

## 4. Full physical dual and its weights

Write the physical dual variables as

\[
Y_{IPO}=\sum_{\lambda,\alpha,p,q,u,v}
Y^{\lambda,\alpha}_{(p,u),(q,v)}
(E^\lambda_{pq})_{IP}\otimes(E^\alpha_{uv})_O,
\qquad
Z_P=\sum_{\beta,a,b}Z^\beta_{ab}(E^\beta_{ab})_P.
\]

These coefficient matrices are free real symmetric variables. The dual is

\[
\min\ \sum_\beta m_\beta\operatorname{Tr}Z^\beta,
\qquad
Y_{IPO}\otimes I_F\succeq\Omega,
\qquad
I_I\otimes Z_P\succeq\operatorname{Tr}_O Y_{IPO}.
\tag{10}
\]

For each \((\lambda,\mu)\), define the embedding

\[
\mathsf J_{\lambda,\mu}(Y)
=\sum_{\alpha,\beta,a,r}\sum_{p,q,u,v}
Y^{\lambda,\alpha}_{(p,u),(q,v)}
|p,j_u\rangle\langle q,j_v|,
\tag{11}
\]

with \(j_u\) in sector \(\mu\). Its constraint is

\[
\mathsf J_{\lambda,\mu}(Y)
\succeq\delta_{\lambda\mu}\frac{|\Phi_\lambda\rangle\langle\Phi_\lambda|}{D^2m_\lambda}.
\tag{12}
\]

There is **no** \(m_\mu/m_\alpha\) factor in (11). Such factors belong to the primal partial trace (8). They cancel in its physical adjoint because the trace pairing on a \((\lambda,\alpha)\) coefficient block has weight \(m_\lambda m_\alpha\), whereas a full \((\lambda,\mu)\) block has weight \(m_\lambda m_\mu\).

The second inequality in (10) becomes

\[
L_\lambda(Z)\succeq\sum_\alpha m_\alpha
\operatorname{Tr}_{\mathbb C^{f^\alpha}}Y^{\lambda,\alpha},
\quad
L_\lambda(Z)=\sum_{\alpha,\beta,r,u}\sum_{a,b}
Z^\beta_{ab}|j_{ua}\rangle\langle j_{ub}|.
\tag{13}
\]

The representation-dimension weights in (9), (10), (12), and (13) are essential. These are full physical dual constraints, not constraints for a restricted coherent dual. Any exactly feasible solution of (10) bounds every deterministic comb.

## 5. Scalar comparison bound

The independent scalar certificate gives

\[
F_{\rm opt}\le\min\{1,C_{\rm path}\},\qquad
C_{\rm path}=\max_{\lambda\vdash_dN}
\frac{\sum_{\alpha\vdash_dk}f^{\lambda/\alpha}m_\alpha}
{D m_\lambda}.
\tag{14}
\]

Here \(f^{\lambda/\alpha}\) counts standard skew tableaux. Equivalently,

\[
f^{\lambda/\alpha}=\sum_{\beta\vdash\ell}c_{\alpha\beta}^{\lambda}f^\beta.
\]

It is not the number \(f^\alpha f^{\lambda/\alpha}\) of all complete Young paths reaching \(\alpha\) after \(k\) steps and ending at \(\lambda\). The original full script confused these counts. The corrected implementation evaluates (14) using exact integers and rational arithmetic; it preserves the unclipped value of \(C_{\rm path}\) and all maximizing diagrams. The scalar bound is not an SDP optimum and need not be tight.

## 6. Rank-one candidates and what an export means

For an exactly positive matrix \(G\), let \(e=\mathbf1\), \(s=e^TGe\). If \(s>0\),

\[
g=\frac{Ge}{\sqrt{s}},\qquad
\widehat G=gg^T=\frac{Gee^TG}{s},\qquad
0\preceq\widehat G\preceq G,\qquad e^T\widehat Ge=s.
\tag{15}
\]

If \(s=0\), take \(\widehat G=0\). The positive map (4) then shows that replacing \(G\) by \(\widehat G\) preserves feasibility with the same \(A\), and preserves its score. This establishes existence of rank-one scored blocks; it does not make an optimizer's floating-point entries exact.

The runner archives the original matrices and records candidate vectors and separate projected diagnostics. The exporter displays the archived \(R(G)\), preserves its labels and coefficients, and does not silently replace it with a rank-one approximation or a completed comb.

The labels specify an **abstract fixed real orthonormal split basis**, including an arbitrary fixed choice in each LR multiplicity space. No computational-basis Schur intertwiners are supplied. Therefore the export is a precise coefficient description relative to that abstract basis, not a tensor in computational coordinates and not explicit encoder/decoder Kraus matrices. It must not be identified entrywise with the original Young-path matrices. This distinction does not affect the optimized values or the validity of the split trace maps.

## 7. Resource estimates and numerical qualification

The full primal has a PSD matrix of dimension \(f^\lambda f^\mu\) for every ordered pair; its independent real scalar-variable count is

\[
\sum_{\lambda,\mu}\frac{f^\lambda f^\mu(f^\lambda f^\mu+1)}2
+\sum_\lambda\frac{f^\lambda(f^\lambda+1)}2.
\]

Default guards limit the largest PSD dimension to 400, the scalar-variable count to 1,000,000, and total PSD matrix entries to 2,000,000. Estimates are not solver memory guarantees: canonicalization and solver factorizations can cost much more than storage of these matrices. Increasing limits requires an explicit run option.

For conditioning, the full dual uses internal variables \(H^{\lambda,\alpha}=D^2m_\lambda Y^{\lambda,\alpha}\) and \(W^\beta=DZ^\beta\). Constraint (12), multiplied by \(D^2m_\lambda\), is formed directly as \(\mathsf J_{\lambda,\mu}(H)\succeq\delta_{\lambda\mu}|\Phi_\lambda\rangle\langle\Phi_\lambda|\). Constraint (13), multiplied by \(D\), is formed as \(L_\lambda(W)\succeq\sum_\alpha m_\alpha\operatorname{Tr}_{\mathbb C^{f^\alpha}}H^{\lambda,\alpha}/(Dm_\lambda)\). The objective is \(D^{-1}\sum_\beta m_\beta\operatorname{Tr}W^\beta\). All multipliers are positive, so this is exactly the same dual. Returned and archived \(Y,Z\) are the physical, unscaled coefficient expressions. Diagnostics retain their unscaled physical slacks as well as the scaled solver-constraint violations.

Acceptance requires successful solver status, finite coefficients, residual and eigenvalue checks, recomputation of the objective, and applicable analytic comparisons. An `optimal` status alone is insufficient. Compare the coherent all-sector result with an independently solved full primal and full dual wherever resource limits permit; use another solver for representative cases. Keep wrapped-sector results separately labelled. Numerical primal–dual agreement and residual checks are evidence at the recorded tolerances, not an interval-arithmetic feasibility certificate or a proof of exact decimal/rational values. Rounded export coefficients and apparently tiny eigenvalues do not establish exact zeros or ranks.
