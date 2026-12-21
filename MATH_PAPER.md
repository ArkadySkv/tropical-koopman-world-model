# Mathematical Foundations: Tropical Minkowski World Modeling

## 1. Maslov Dequantization & Idempotent Semifield $\mathbb{R}_{\max}$
In the Maslov dequantization limit ($\hbar \to 0$), exponential path integrals contract onto the idempotent semifield $\mathbb{R}_{\max} = (\mathbb{R} \cup \{-\infty\}, \oplus, \otimes)$ where $a \oplus b = \max(a, b)$ and $a \otimes b = a + b$ (Baccelli et al., 1992, Ch. 1 & 3; Litvinov, 2007).

## 2. Minkowski Extreme-Ray Generator Bundle
By the Minkowski-Weyl theorem for $\max$-plus convex cones (Gaubert & Katz, 2007, §2), any polyhedral corridor in latent space $\mathbb{R}^d$ is spanned by $R$ extreme rays $\mathbf{U} \in \mathbb{R}^{d\times R}$ and $\mathbf{V} \in \mathbb{R}^{R\times d}$:

$$z_{\text{mid},r} = \bigoplus_{d=1}^{D} (z_d \otimes U_{dr}) = \max_{d=1\dots D}(z_d + U_{dr}), \qquad z_{\text{trop},d} = \bigoplus_{r=1}^{R} (z_{\text{mid},r} \otimes V_{rd}) = \max_{r=1\dots R}(z_{\text{mid},r} + V_{rd}).$$

This replaces $O(d^2)$ dense Koopman matrix multiplications with $O(dR)$ additions and maxima.

## 3. Freudenthal Simplicial Tiling & Swarm Convoy Contraction
Planar vehicle coordinates $(x_i, y_i)$ are mapped onto the $A_2^*$ Freudenthal simplicial lattice $(u_i, v_i, w_i) = (\lfloor s x_i \rfloor, \lfloor s y_i \rfloor, \lfloor s(x_i - y_i) \rfloor)$. Convoys within $4.5\,\text{m}$ are contracted by inverse cluster multiplicity $w_i = \left(\sum_j \mathbb{I}[\|\mathbf{p}_i - \mathbf{p}_j\|_2 < 4.5]\right)^{-1}$ prior to Minkowski bundle projection.
