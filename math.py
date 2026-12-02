import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Matrix Diagonalization & Engineering Applications",
    layout="wide",
)

# --- Sidebar: Project Info & Matrix Selection ---
st.sidebar.title("SIMATS Engineering")
st.sidebar.caption("Engineering Mathematics — Matrix Diagonalization")
st.sidebar.markdown(
    """
    **Presented By:**
    - Sreevathsan.K (`1924260100`)
    - S.Sai Sathwik. (`1971260033`)
    - Adleo Frroah R.V. (`1914260100`)

    **Supervision of:** D.Thamizhisai
    """
)

st.sidebar.divider()
preset = st.sidebar.selectbox(
    "Choose a Matrix Preset",
    [
        "Example B (Slide 9–11): [[4, 1], [2, 3]]",
        "Example A (Slide 2 & 11): [[4, 1], [0, 2]]",
        "Stable Damped System: [[-2, 1], [0, -3]]",
        "Defective (Non-Diagonalizable): [[2, 1], [0, 2]]",
        "Custom Matrix",
    ],
)

if preset == "Example B (Slide 9–11): [[4, 1], [2, 3]]":
    default_A = np.array([[4.0, 1.0], [2.0, 3.0]])
    size = 2
elif preset == "Example A (Slide 2 & 11): [[4, 1], [0, 2]]":
    default_A = np.array([[4.0, 1.0], [0.0, 2.0]])
    size = 2
elif preset == "Stable Damped System: [[-2, 1], [0, -3]]":
    default_A = np.array([[-2.0, 1.0], [0.0, -3.0]])
    size = 2
elif preset == "Defective (Non-Diagonalizable): [[2, 1], [0, 2]]":
    default_A = np.array([[2.0, 1.0], [0.0, 2.0]])
    size = 2
else:
    size = st.sidebar.radio("Matrix Size (n × n)", [2, 3], horizontal=True)
    default_A = np.eye(size)


def format_matrix_latex(M: np.ndarray, decimals: int = 3) -> str:
    rows = []
    for row in M:
        formatted = []
        for val in row:
            if np.iscomplexobj(val) and abs(val.imag) > 1e-8:
                formatted.append(f"{val.real:.{decimals}f}{val.imag:+.{decimals}f}j")
            else:
                v = float(np.real(val))
                if abs(v - round(v)) < 1e-8:
                    formatted.append(f"{int(round(v))}")
                else:
                    formatted.append(f"{v:.{decimals}f}")
        rows.append(" & ".join(formatted))
    return r"\begin{bmatrix} " + r" \\ ".join(rows) + r" \end{bmatrix}"


st.title("Matrix Diagonalization and Its Engineering Applications")
st.markdown("Interactive solver for $P^{-1}AP = D$, matrix powers $A^n = PD^nP^{-1}$, and decoupled systems $\\dot{z} = Dz$.")

tab1, tab2, tab3 = st.tabs(
    ["Diagonalization & Decoupled Modes", "Verification Results", "Engineering Applications"]
)

# --- Tab 1: Interactive Solver ---
with tab1:
    st.subheader("1. Input Coupled System Matrix $A$")
    A = np.zeros((size, size), dtype=float)
    cols = st.columns(size)
    for i in range(size):
        for j in range(size):
            with cols[j]:
                A[i, j] = st.number_input(
                    f"A[{i+1},{j+1}]",
                    value=float(default_A[i, j]),
                    step=1.0,
                    key=f"cell_{preset}_{size}_{i}_{j}",
                )

    st.latex(rf"A = {format_matrix_latex(A)}")

    # Compute eigenvalues & eigenvectors
    eigvals, eigvecs = np.linalg.eig(A)
    rank_P = np.linalg.matrix_rank(eigvecs, tol=1e-8)
    is_diagonalizable = rank_P == size

    st.subheader("2. Eigenvalues ($\\lambda$) & Eigenvectors ($P$)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Eigenvalues:**")
        for idx, lam in enumerate(eigvals, start=1):
            if abs(np.imag(lam)) > 1e-8:
                st.write(f"- $\\lambda_{idx} = {lam.real:.3f} {lam.imag:+.3f}j$")
            else:
                st.write(f"- $\\lambda_{idx} = {np.real(lam):.4g}$")

    with c2:
        st.markdown("**Eigenvector Matrix $P$:**")
        st.latex(rf"P = {format_matrix_latex(eigvecs)}")
        st.caption(f"Rank of $P$: {rank_P} / {size} | det($P$) = {np.linalg.det(eigvecs):.4g}")

    if not is_diagonalizable:
        st.error(
            "This matrix is **defective** (fewer than $n$ linearly independent eigenvectors), so $P$ is not invertible and $A$ cannot be diagonalized."
        )
    else:
        P_inv = np.linalg.inv(eigvecs)
        D = P_inv @ A @ eigvecs
        D_clean = np.diag(eigvals)

        st.subheader("3. Diagonalization ($D = P^{-1}AP$)")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.latex(rf"D = P^{{-1}}AP = {format_matrix_latex(D_clean)}")
        with d_col2:
            recon_err = np.linalg.norm(eigvecs @ D_clean @ P_inv - A)
            st.metric("Reconstruction Error ||PDP⁻¹ - A||", f"{recon_err:.2e}")

        # Matrix Power A^n
        st.subheader("4. Decoupled Solutions: Matrix Power $A^n = PD^nP^{-1}$ & Dynamics")
        n_power = st.slider("Select power n", min_value=1, max_value=15, value=5)
        D_n = np.diag(eigvals ** n_power)
        A_n = np.real_if_close(eigvecs @ D_n @ P_inv)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.latex(rf"D^{{{n_power}}} = {format_matrix_latex(D_n)}")
        with p_col2:
            st.latex(rf"A^{{{n_power}}} = PD^{{{n_power}}}P^{{-1}} = {format_matrix_latex(A_n)}")

        # Differential System & Stability
        st.markdown("**Decoupled Differential Modes ($\\dot{z} = Dz$, where $x = Pz$):**")
        for idx, lam in enumerate(eigvals, start=1):
            re_val = float(np.real(lam))
            if re_val < -1e-8:
                status = "Decays (Stable)"
            elif re_val > 1e-8:
                status = "Grows (Unstable)"
            else:
                status = "Constant / Oscillatory (Neutral)"
            st.write(f"- Mode {idx}: $\\dot{{z}}_{idx} = {np.real(lam):.4g}\\,z_{idx}$ → **{status}**")

        # Plot modal trajectories
        t_max = st.slider("Simulation time horizon (t)", 0.2, 5.0, 1.5, step=0.1)
        t = np.linspace(0, t_max, 200)
        z0 = np.ones(size)

        fig, ax = plt.subplots(figsize=(7, 3.5))
        for idx, lam in enumerate(eigvals):
            z_t = np.real(z0[idx] * np.exp(lam * t))
            ax.plot(t, z_t, label=f"Mode z_{idx+1}(t), λ={np.real(lam):.3g}", linewidth=2)
        ax.set_title("Independent Modal Evolution z_i(t) = z_i(0) e^(λ_i t)")
        ax.set_xlabel("Time (t)")
        ax.set_ylabel("Modal Amplitude z_i(t)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)

# --- Tab 2: Verification Results (Slide 11) ---
with tab2:
    st.subheader("Verification Against Presentation Benchmarks (Slide 11)")

    A_ex_a = np.array([[4, 1], [0, 2]], dtype=float)
    A_ex_b = np.array([[4, 1], [2, 3]], dtype=float)

    vals_a = np.sort(np.real(np.linalg.eigvals(A_ex_a)))[::-1]
    vals_b = np.sort(np.real(np.linalg.eigvals(A_ex_b)))[::-1]
    A_b5 = np.linalg.matrix_power(A_ex_b.astype(int), 5)
    expected_b5 = np.array([[2094, 1031], [2062, 1063]])

    results_df = pd.DataFrame(
        [
            {
                "Check": "Ex. A: P⁻¹AP",
                "Expected": "diag(4, 2)",
                "Obtained": f"diag({vals_a[0]:.0f}, {vals_a[1]:.0f})",
                "Status": "Pass" if np.allclose(vals_a, [4, 2]) else "Fail",
            },
            {
                "Check": "Ex. B: P⁻¹AP",
                "Expected": "diag(5, 2)",
                "Obtained": f"diag({vals_b[0]:.0f}, {vals_b[1]:.0f})",
                "Status": "Pass" if np.allclose(vals_b, [5, 2]) else "Fail",
            },
            {
                "Check": "Ex. B: A⁵ = PD⁵P⁻¹",
                "Expected": "[[2094, 1031], [2062, 1063]]",
                "Obtained": str(A_b5.tolist()),
                "Status": "Pass" if np.array_equal(A_b5, expected_b5) else "Fail",
            },
            {
                "Check": "Ex. B: Decoupled Modes",
                "Expected": "ż₁ = 5z₁, ż₂ = 2z₂",
                "Obtained": f"ż₁ = {vals_b[0]:.0f}z₁, ż₂ = {vals_b[1]:.0f}z₂",
                "Status": "Pass" if np.allclose(vals_b, [5, 2]) else "Fail",
            },
        ]
    )
    st.dataframe(results_df, use_container_width=True, hide_index=True)

# --- Tab 3: Engineering Applications & References ---
with tab3:
    st.subheader("Engineering Applications (Slide 12)")
    app_cols = st.columns(2)
    with app_cols[0]:
        st.info(
            "**1. Modal Analysis (Civil & Mechanical)**\n\n"
            "- **Buildings & Bridges:** Natural frequencies and mode shapes help avoid resonance during earthquakes and wind.\n"
            "- **Cars & Aircraft:** Decouples equations of motion to reduce suspension vibration and wing flutter."
        )
        st.info(
            "**2. Control Systems (Drones, Robots, Cruise Control)**\n\n"
            "- Eigenvalues of the state matrix $A$ determine system poles and stability (negative real parts decay; positive grow)."
        )
    with app_cols[1]:
        st.info(
            "**3. Signal Processing & PCA (ECG/EEG, Imaging)**\n\n"
            "- Diagonalizing the covariance matrix keeps dominant principal directions while rejecting noise for compression and recognition."
        )
        st.info(
            "**4. Power Systems (Grid Stability)**\n\n"
            "- Small-signal modal analysis identifies poorly damped oscillatory modes across large networks to prevent blackouts."
        )

    st.subheader("References (Slide 14)")
    st.markdown(
        """
        1. Strang, G., *Linear Algebra and Its Applications*, 4th ed., Cengage Learning, 2006.
        2. Kreyszig, E., *Advanced Engineering Mathematics*, 10th ed., Wiley, 2011.
        3. Inman, D. J., *Engineering Vibration*, 4th ed., Pearson, 2013.
        4. Ogata, K., *Modern Control Engineering*, 5th ed., Prentice Hall, 2010.
        5. Jolliffe, I. T., *Principal Component Analysis*, 2nd ed., Springer, 2002.
        6. Kundur, P., *Power System Stability and Control*, McGraw-Hill, 1994.
        """
    )
