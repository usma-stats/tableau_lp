"""
Interactive Tableau Pivot Method Tutorial
Learn how to solve Linear Programs using the Simplex Method
"""

import streamlit as st
import numpy as np
import pandas as pd
from fractions import Fraction

st.set_page_config(
    page_title="Tableau Pivot Method Tutorial",
    page_icon="📊",
    layout="wide"
)

# Helper functions
def to_fraction_str(val):
    """Convert a float to a fraction string for cleaner display."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    frac = Fraction(val).limit_denominator(1000)
    return str(frac)

def create_tableau_df(tableau, basic_vars, num_vars, num_constraints):
    """Create a DataFrame representation of the tableau."""
    var_names = [f"x{i+1}" for i in range(num_vars)]
    slack_names = [f"s{i+1}" for i in range(num_constraints)]
    col_names = var_names + slack_names + ["RHS"]
    row_names = basic_vars + ["z"]

    df = pd.DataFrame(tableau, columns=col_names, index=row_names)
    return df

def format_tableau_display(df, pivot_col=None, pivot_row=None):
    """Format tableau for display with optional highlighting."""
    def highlight_pivot(val, row_idx, col_idx):
        if pivot_row is not None and pivot_col is not None:
            if row_idx == pivot_row and col_idx == pivot_col:
                return 'background-color: #ff6b6b; font-weight: bold'
            elif row_idx == pivot_row:
                return 'background-color: #ffd93d'
            elif col_idx == pivot_col:
                return 'background-color: #6bcb77'
        return ''

    return df

def find_pivot_column(tableau):
    """Find the entering variable (most negative in objective row)."""
    obj_row = tableau[-1, :-1]
    min_val = np.min(obj_row)
    if min_val >= -1e-9:
        return None  # Optimal
    return np.argmin(obj_row)

def find_pivot_row(tableau, pivot_col):
    """Find the leaving variable using minimum ratio test."""
    rhs = tableau[:-1, -1]
    col = tableau[:-1, pivot_col]

    ratios = []
    for i in range(len(rhs)):
        if col[i] > 1e-9:
            ratios.append((rhs[i] / col[i], i))

    if not ratios:
        return None  # Unbounded

    return min(ratios, key=lambda x: x[0])[1]

def pivot_operation(tableau, pivot_row, pivot_col):
    """Perform the pivot operation."""
    new_tableau = tableau.copy()
    pivot_element = new_tableau[pivot_row, pivot_col]

    # Normalize pivot row
    new_tableau[pivot_row] = new_tableau[pivot_row] / pivot_element

    # Eliminate other entries in pivot column
    for i in range(len(new_tableau)):
        if i != pivot_row:
            factor = new_tableau[i, pivot_col]
            new_tableau[i] = new_tableau[i] - factor * new_tableau[pivot_row]

    return new_tableau

def get_solution(tableau, basic_vars, num_vars):
    """Extract the solution from the tableau."""
    solution = {}
    for i in range(num_vars):
        var_name = f"x{i+1}"
        if var_name in basic_vars:
            row_idx = basic_vars.index(var_name)
            solution[var_name] = tableau[row_idx, -1]
        else:
            solution[var_name] = 0
    return solution

# Main app
st.title("📊 Tableau Pivot Method Tutorial")
st.markdown("*Learn to solve Linear Programs step by step*")

# Sidebar for navigation
section = st.sidebar.radio(
    "📚 Tutorial Sections",
    ["1. Introduction", "2. Standard Form", "3. Initial Tableau",
     "4. Pivot Selection", "5. Pivot Operation", "6. Interactive Solver",
     "7. Practice Problems"]
)

# Section 1: Introduction
if section == "1. Introduction":
    st.header("1. Introduction to Linear Programming")

    st.markdown("""
    ### What is Linear Programming?

    **Linear Programming (LP)** is a method to achieve the best outcome in a mathematical model
    whose requirements are represented by linear relationships.

    ### Components of an LP Problem:

    1. **Decision Variables**: The unknowns we want to find (x₁, x₂, ...)
    2. **Objective Function**: What we want to maximize or minimize
    3. **Constraints**: Limitations on our decision variables
    4. **Non-negativity**: Variables must be ≥ 0

    ### Example Problem:
    """)

    st.latex(r"""
    \begin{aligned}
    \text{Maximize} \quad & z = 3x_1 + 2x_2 \\
    \text{Subject to:} \quad & x_1 + x_2 \leq 4 \\
    & 2x_1 + x_2 \leq 6 \\
    & x_1, x_2 \geq 0
    \end{aligned}
    """)

    st.markdown("""
    ### The Simplex Method (Tableau Pivot Method)

    The **Tableau Pivot Method** is an algorithm for solving LP problems by:
    1. Converting the problem to standard form
    2. Setting up an initial tableau
    3. Iteratively improving the solution through **pivot operations**
    4. Stopping when no improvement is possible (optimal solution found)

    > 💡 **Key Idea**: We move from one corner point (vertex) of the feasible region
    > to an adjacent corner point, always improving the objective value.
    """)

    st.info("👉 Use the sidebar to navigate through the tutorial sections!")

# Section 2: Standard Form
elif section == "2. Standard Form":
    st.header("2. Converting to Standard Form")

    st.markdown("""
    ### Standard Form Requirements:

    1. All constraints must be **equalities** (=)
    2. All variables must be **non-negative**
    3. The right-hand side (RHS) of constraints must be **non-negative**

    ### Converting ≤ Constraints:

    We add **slack variables** to convert inequalities to equalities.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Form:**")
        st.latex(r"""
        \begin{aligned}
        \text{Max} \quad & z = 3x_1 + 2x_2 \\
        \text{s.t.} \quad & x_1 + x_2 \leq 4 \\
        & 2x_1 + x_2 \leq 6 \\
        & x_1, x_2 \geq 0
        \end{aligned}
        """)

    with col2:
        st.markdown("**Standard Form:**")
        st.latex(r"""
        \begin{aligned}
        \text{Max} \quad & z = 3x_1 + 2x_2 + 0s_1 + 0s_2 \\
        \text{s.t.} \quad & x_1 + x_2 + s_1 = 4 \\
        & 2x_1 + x_2 + s_2 = 6 \\
        & x_1, x_2, s_1, s_2 \geq 0
        \end{aligned}
        """)

    st.markdown("""
    ### Understanding Slack Variables:

    - **s₁** represents unused resources in constraint 1
    - **s₂** represents unused resources in constraint 2
    - At the start, we haven't used any decision variables, so all resources are "slack"

    ### Try It Yourself:
    """)

    st.markdown("Convert the following to standard form:")
    st.latex(r"x_1 + 2x_2 \leq 10")

    with st.expander("Show Answer"):
        st.latex(r"x_1 + 2x_2 + s_1 = 10")
        st.markdown("We added slack variable **s₁** to convert the ≤ to =")

# Section 3: Initial Tableau
elif section == "3. Initial Tableau":
    st.header("3. Setting Up the Initial Tableau")

    st.markdown("""
    ### Tableau Structure:

    The tableau is a matrix that represents our LP problem in a compact form.
    """)

    # Example tableau
    example_data = {
        'x₁': [1, 2, -3],
        'x₂': [1, 1, -2],
        's₁': [1, 0, 0],
        's₂': [0, 1, 0],
        'RHS': [4, 6, 0]
    }
    example_df = pd.DataFrame(example_data, index=['s₁', 's₂', 'z'])

    st.markdown("**Initial Tableau for our example:**")
    st.dataframe(example_df, use_container_width=True)

    st.markdown("""
    ### Reading the Tableau:

    | Component | Location | Description |
    |-----------|----------|-------------|
    | **Constraint coefficients** | Top rows (except last) | Coefficients of variables |
    | **Objective row** | Last row | Negative of objective coefficients |
    | **RHS** | Last column | Right-hand side values |
    | **Basic variables** | Row labels | Variables currently in the solution |

    ### Key Points:

    1. **Basic Variables** (in solution): s₁ = 4, s₂ = 6
    2. **Non-basic Variables** (= 0): x₁ = 0, x₂ = 0
    3. **Current Objective Value**: z = 0 (from RHS of z-row)

    ### Why Negative Coefficients in z-row?

    We rewrite the objective: **z - 3x₁ - 2x₂ = 0**

    So the tableau stores -3 and -2 in the z-row.
    """)

    st.success("""
    💡 **Initial Basic Feasible Solution**:
    x₁ = 0, x₂ = 0, s₁ = 4, s₂ = 6, z = 0
    """)

# Section 4: Pivot Selection
elif section == "4. Pivot Selection":
    st.header("4. Selecting the Pivot Element")

    st.markdown("""
    ### The Pivot Element

    The **pivot element** is at the intersection of:
    - **Pivot Column** (entering variable)
    - **Pivot Row** (leaving variable)

    ---

    ### Step 1: Choose the Pivot Column (Entering Variable)

    **Rule**: Select the column with the **most negative** value in the objective (z) row.

    > 🤔 **Why?** Negative values indicate that increasing that variable will increase z.
    """)

    # Interactive example
    example_data = {
        'x₁': [1, 2, -3],
        'x₂': [1, 1, -2],
        's₁': [1, 0, 0],
        's₂': [0, 1, 0],
        'RHS': [4, 6, 0]
    }
    example_df = pd.DataFrame(example_data, index=['s₁', 's₂', 'z'])

    st.markdown("**Look at the z-row (bottom row):**")

    # Highlight the z-row
    def highlight_z_row(row):
        if row.name == 'z':
            return ['background-color: #e8f4f8'] * len(row)
        return [''] * len(row)

    st.dataframe(example_df.style.apply(highlight_z_row, axis=1), use_container_width=True)

    st.markdown("""
    In the z-row: **-3**, **-2**, 0, 0

    Most negative = **-3** → Pivot column is **x₁**

    ---

    ### Step 2: Choose the Pivot Row (Leaving Variable)

    **Rule**: Use the **Minimum Ratio Test**

    For each positive entry in the pivot column:
    """)

    st.latex(r"\text{Ratio} = \frac{\text{RHS}}{\text{Pivot column entry}}")

    st.markdown("Select the row with the **smallest ratio**.")

    st.markdown("""
    **For our example (pivot column = x₁):**

    | Row | RHS | Pivot Col (x₁) | Ratio |
    |-----|-----|----------------|-------|
    | s₁  | 4   | 1              | 4/1 = 4 |
    | s₂  | 6   | 2              | 6/2 = 3 ✓ |

    Minimum ratio = **3** → Pivot row is **s₂**

    ---

    ### The Pivot Element
    """)

    # Highlight pivot element
    def highlight_pivot(df):
        styles = pd.DataFrame('', index=df.index, columns=df.columns)
        styles.loc['s₂', 'x₁'] = 'background-color: #ff6b6b; font-weight: bold'
        return styles

    st.dataframe(example_df.style.apply(highlight_pivot, axis=None), use_container_width=True)

    st.success("**Pivot Element** = 2 (at row s₂, column x₁)")

    st.warning("""
    ⚠️ **Important Rules:**
    - Only consider **positive** entries in the pivot column for the ratio test
    - If no positive entries exist, the problem is **unbounded**
    - If all z-row entries are ≥ 0, we've reached the **optimal solution**
    """)

# Section 5: Pivot Operation
elif section == "5. Pivot Operation":
    st.header("5. Performing the Pivot Operation")

    st.markdown("""
    ### Goal of Pivoting

    Transform the pivot column into a unit vector with:
    - **1** in the pivot row
    - **0** everywhere else

    This makes the entering variable (x₁) become a basic variable.

    ---

    ### Step-by-Step Pivot Process

    **Starting Tableau:**
    """)

    before_data = {
        'x₁': [1, 2, -3],
        'x₂': [1, 1, -2],
        's₁': [1, 0, 0],
        's₂': [0, 1, 0],
        'RHS': [4, 6, 0]
    }
    before_df = pd.DataFrame(before_data, index=['s₁', 's₂', 'z'])
    st.dataframe(before_df, use_container_width=True)

    st.markdown("""
    **Pivot element**: Row s₂, Column x₁ (value = 2)

    ---

    ### Step 1: Normalize the Pivot Row

    Divide the entire pivot row by the pivot element to make the pivot element = 1.
    """)

    st.latex(r"\text{New Row } s_2 = \frac{\text{Old Row } s_2}{2}")

    st.code("s₂: [2, 1, 0, 1, 6] ÷ 2 = [1, 0.5, 0, 0.5, 3]")

    st.markdown("""
    ---

    ### Step 2: Eliminate Other Entries in Pivot Column

    For each other row, subtract a multiple of the pivot row to make the pivot column entry = 0.
    """)

    st.latex(r"\text{New Row } s_1 = \text{Old Row } s_1 - (1) \times \text{New Pivot Row}")
    st.code("s₁: [1, 1, 1, 0, 4] - 1×[1, 0.5, 0, 0.5, 3] = [0, 0.5, 1, -0.5, 1]")

    st.latex(r"\text{New Row } z = \text{Old Row } z - (-3) \times \text{New Pivot Row}")
    st.code("z: [-3, -2, 0, 0, 0] + 3×[1, 0.5, 0, 0.5, 3] = [0, -0.5, 0, 1.5, 9]")

    st.markdown("---\n\n**Result After Pivot:**")

    after_data = {
        'x₁': [0, 1, 0],
        'x₂': [0.5, 0.5, -0.5],
        's₁': [1, 0, 0],
        's₂': [-0.5, 0.5, 1.5],
        'RHS': [1, 3, 9]
    }
    after_df = pd.DataFrame(after_data, index=['s₁', 'x₁', 'z'])
    st.dataframe(after_df, use_container_width=True)

    st.success("""
    **New Basic Feasible Solution:**
    - x₁ = 3, x₂ = 0, s₁ = 1, s₂ = 0
    - **z = 9** (improved from 0!)
    """)

    st.markdown("""
    ### Are We Done?

    Check the z-row: [0, **-0.5**, 0, 1.5]

    There's still a negative entry (-0.5 for x₂), so we need another pivot!
    """)

# Section 6: Interactive Solver
elif section == "6. Interactive Solver":
    st.header("6. Interactive Tableau Solver")

    st.markdown("Practice solving LP problems step by step!")

    # Problem selection
    problem = st.selectbox(
        "Choose a problem:",
        ["Example 1: Simple 2-variable (2 iterations)",
         "Example 2: Klee-Minty style (3 iterations)",
         "Example 3: Three variables",
         "Custom Problem"]
    )

    if problem == "Example 1: Simple 2-variable (2 iterations)":
        st.latex(r"""
        \begin{aligned}
        \text{Maximize} \quad & z = 3x_1 + 2x_2 \\
        \text{Subject to:} \quad & x_1 + x_2 \leq 4 \\
        & 2x_1 + x_2 \leq 6 \\
        & x_1, x_2 \geq 0
        \end{aligned}
        """)
        st.info("This problem takes **2 iterations** to solve.")

        initial_tableau = np.array([
            [1, 1, 1, 0, 4],
            [2, 1, 0, 1, 6],
            [-3, -2, 0, 0, 0]
        ], dtype=float)
        num_vars = 2
        num_constraints = 2
        initial_basic = ['s1', 's2']

    elif problem == "Example 2: Klee-Minty style (3 iterations)":
        st.latex(r"""
        \begin{aligned}
        \text{Maximize} \quad & z = 4x_1 + 2x_2 \\
        \text{Subject to:} \quad & x_1 \leq 4 \\
        & 4x_1 + x_2 \leq 20 \\
        & 8x_1 + 4x_2 \leq 100 \\
        & x_1, x_2 \geq 0
        \end{aligned}
        """)
        st.info("""This is a **Klee-Minty style** problem that takes **3 iterations** to solve.
        Notice how the simplex method zigzags through vertices before finding the optimal!""")

        initial_tableau = np.array([
            [1, 0, 1, 0, 0, 4],
            [4, 1, 0, 1, 0, 20],
            [8, 4, 0, 0, 1, 100],
            [-4, -2, 0, 0, 0, 0]
        ], dtype=float)
        num_vars = 2
        num_constraints = 3
        initial_basic = ['s1', 's2', 's3']

    elif problem == "Example 3: Three variables":
        st.latex(r"""
        \begin{aligned}
        \text{Maximize} \quad & z = 5x_1 + 4x_2 + 3x_3 \\
        \text{Subject to:} \quad & 2x_1 + 3x_2 + x_3 \leq 5 \\
        & 4x_1 + 2x_2 + 3x_3 \leq 11 \\
        & 3x_1 + 4x_2 + 2x_3 \leq 8 \\
        & x_1, x_2, x_3 \geq 0
        \end{aligned}
        """)
        st.info("A **3-variable** problem to practice with more columns.")

        initial_tableau = np.array([
            [2, 3, 1, 1, 0, 0, 5],
            [4, 2, 3, 0, 1, 0, 11],
            [3, 4, 2, 0, 0, 1, 8],
            [-5, -4, -3, 0, 0, 0, 0]
        ], dtype=float)
        num_vars = 3
        num_constraints = 3
        initial_basic = ['s1', 's2', 's3']

    else:  # Custom Problem
        st.markdown("### Enter Your Problem")

        col1, col2 = st.columns(2)
        with col1:
            num_vars = st.number_input("Number of decision variables:", 2, 5, 2)
        with col2:
            num_constraints = st.number_input("Number of constraints:", 1, 5, 2)

        st.markdown("**Objective coefficients** (maximize):")
        obj_coeffs = []
        cols = st.columns(num_vars)
        for i, col in enumerate(cols):
            with col:
                c = st.number_input(f"c{i+1}", value=1.0, key=f"obj_{i}")
                obj_coeffs.append(c)

        st.markdown("**Constraint coefficients and RHS:**")
        constraint_matrix = []
        rhs = []
        for i in range(num_constraints):
            st.markdown(f"Constraint {i+1}:")
            cols = st.columns(num_vars + 1)
            row = []
            for j, col in enumerate(cols[:-1]):
                with col:
                    a = st.number_input(f"a{i+1}{j+1}", value=1.0, key=f"a_{i}_{j}")
                    row.append(a)
            with cols[-1]:
                b = st.number_input(f"b{i+1} (≤)", value=1.0, key=f"b_{i}")
                rhs.append(b)
            constraint_matrix.append(row)

        # Build initial tableau
        initial_tableau = np.zeros((num_constraints + 1, num_vars + num_constraints + 1))
        for i in range(num_constraints):
            initial_tableau[i, :num_vars] = constraint_matrix[i]
            initial_tableau[i, num_vars + i] = 1
            initial_tableau[i, -1] = rhs[i]
        initial_tableau[-1, :num_vars] = [-c for c in obj_coeffs]
        initial_basic = [f's{i+1}' for i in range(num_constraints)]

    # Initialize session state
    if 'tableau' not in st.session_state or st.button("Reset Problem"):
        st.session_state.tableau = initial_tableau.copy()
        st.session_state.basic_vars = initial_basic.copy()
        st.session_state.iteration = 0
        st.session_state.history = [(initial_tableau.copy(), initial_basic.copy())]
        st.session_state.message = ""

    st.markdown("---")

    # Display current tableau
    st.subheader(f"Iteration {st.session_state.iteration}")

    tableau = st.session_state.tableau
    basic_vars = st.session_state.basic_vars

    # Create display dataframe
    var_names = [f"x{i+1}" for i in range(num_vars)]
    slack_names = [f"s{i+1}" for i in range(num_constraints)]
    col_names = var_names + slack_names + ["RHS"]
    row_names = basic_vars + ["z"]

    display_df = pd.DataFrame(
        [[to_fraction_str(val) for val in row] for row in tableau],
        columns=col_names,
        index=row_names
    )

    # Find pivot column and row
    pivot_col = find_pivot_column(tableau)

    if pivot_col is None:
        st.success("🎉 **Optimal Solution Found!**")

        solution = get_solution(tableau, basic_vars, num_vars)
        st.markdown("**Solution:**")
        for var, val in solution.items():
            st.write(f"- {var} = {to_fraction_str(val)}")
        st.write(f"- **z = {to_fraction_str(tableau[-1, -1])}**")

        st.dataframe(display_df, use_container_width=True)

    else:
        pivot_row = find_pivot_row(tableau, pivot_col)

        if pivot_row is None:
            st.error("Problem is **unbounded** - no optimal solution exists!")
        else:
            # Highlight tableau
            def highlight_pivot_cells(df):
                styles = pd.DataFrame('', index=df.index, columns=df.columns)
                col_name = col_names[pivot_col]
                row_name = row_names[pivot_row]

                # Highlight pivot column (green)
                for idx in df.index:
                    styles.loc[idx, col_name] = 'background-color: #90EE90'

                # Highlight pivot row (yellow)
                for col in df.columns:
                    styles.loc[row_name, col] = 'background-color: #FFD700'

                # Highlight pivot element (red)
                styles.loc[row_name, col_name] = 'background-color: #FF6B6B; font-weight: bold'

                return styles

            st.dataframe(display_df.style.apply(highlight_pivot_cells, axis=None), use_container_width=True)

            # Show current solution
            st.markdown("**Current Solution:**")
            solution = get_solution(tableau, basic_vars, num_vars)
            sol_str = ", ".join([f"{var} = {to_fraction_str(val)}" for var, val in solution.items()])
            st.write(f"{sol_str}, z = {to_fraction_str(tableau[-1, -1])}")

            # Pivot information
            st.markdown("---")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.info(f"**Pivot Column**: {col_names[pivot_col]}\n\n(Most negative in z-row: {to_fraction_str(tableau[-1, pivot_col])})")

            with col2:
                # Show ratio test
                ratios_str = "**Ratio Test:**\n"
                for i in range(num_constraints):
                    if tableau[i, pivot_col] > 1e-9:
                        ratio = tableau[i, -1] / tableau[i, pivot_col]
                        marker = " ✓" if i == pivot_row else ""
                        ratios_str += f"\n{row_names[i]}: {to_fraction_str(tableau[i, -1])}/{to_fraction_str(tableau[i, pivot_col])} = {to_fraction_str(ratio)}{marker}"
                    else:
                        ratios_str += f"\n{row_names[i]}: --"
                st.info(ratios_str)

            with col3:
                st.info(f"**Pivot Row**: {row_names[pivot_row]}\n\n**Pivot Element**: {to_fraction_str(tableau[pivot_row, pivot_col])}")

            # Perform pivot button
            if st.button("▶ Perform Pivot", type="primary"):
                # Perform the pivot
                new_tableau = pivot_operation(tableau, pivot_row, pivot_col)

                # Update basic variables
                entering_var = col_names[pivot_col]
                new_basic = basic_vars.copy()
                new_basic[pivot_row] = entering_var

                # Update session state
                st.session_state.tableau = new_tableau
                st.session_state.basic_vars = new_basic
                st.session_state.iteration += 1
                st.session_state.history.append((new_tableau.copy(), new_basic.copy()))

                st.rerun()

            # Show history
            if len(st.session_state.history) > 1:
                with st.expander("📜 Show Iteration History"):
                    for i, (hist_tab, hist_basic) in enumerate(st.session_state.history):
                        st.markdown(f"**Iteration {i}:**")
                        hist_df = pd.DataFrame(
                            [[to_fraction_str(val) for val in row] for row in hist_tab],
                            columns=col_names,
                            index=hist_basic + ["z"]
                        )
                        st.dataframe(hist_df, use_container_width=True)

# Section 7: Practice Problems
elif section == "7. Practice Problems":
    st.header("7. Practice Problems")

    st.markdown("Test your understanding with these problems!")

    # Problem 1
    st.subheader("Problem 1: Identify the Pivot Element")

    prob1_data = {
        'x₁': [2, 1, -4],
        'x₂': [1, 3, -3],
        's₁': [1, 0, 0],
        's₂': [0, 1, 0],
        'RHS': [8, 9, 0]
    }
    prob1_df = pd.DataFrame(prob1_data, index=['s₁', 's₂', 'z'])
    st.dataframe(prob1_df, use_container_width=True)

    with st.form("problem1"):
        col1, col2 = st.columns(2)
        with col1:
            p1_col = st.selectbox("Pivot Column:", ['x₁', 'x₂', 's₁', 's₂'])
        with col2:
            p1_row = st.selectbox("Pivot Row:", ['s₁', 's₂'])

        submitted1 = st.form_submit_button("Check Answer")
        if submitted1:
            if p1_col == 'x₁' and p1_row == 's₁':
                st.success("✅ Correct! x₁ has the most negative coefficient (-4), and the ratio test gives s₁ (8/2=4) < s₂ (9/1=9)")
            else:
                st.error("❌ Try again! Look for the most negative z-row entry, then apply the minimum ratio test.")

    st.markdown("---")

    # Problem 2
    st.subheader("Problem 2: Perform the Pivot")

    st.markdown("Given this tableau with pivot element at (s₁, x₁):")

    prob2_data = {
        'x₁': ['**1**', 2, -2],
        'x₂': [1, 1, -1],
        's₁': [1, 0, 0],
        's₂': [0, 1, 0],
        'RHS': [3, 8, 0]
    }
    prob2_df = pd.DataFrame(prob2_data, index=['s₁', 's₂', 'z'])
    st.dataframe(prob2_df, use_container_width=True)

    st.markdown("What is the new RHS column after pivoting?")

    with st.form("problem2"):
        col1, col2, col3 = st.columns(3)
        with col1:
            ans1 = st.number_input("Row 1 (x₁) RHS:", value=0.0)
        with col2:
            ans2 = st.number_input("Row 2 (s₂) RHS:", value=0.0)
        with col3:
            ans3 = st.number_input("Row 3 (z) RHS:", value=0.0)

        submitted2 = st.form_submit_button("Check Answer")
        if submitted2:
            if abs(ans1 - 3) < 0.01 and abs(ans2 - 2) < 0.01 and abs(ans3 - 6) < 0.01:
                st.success("✅ Correct! Row 1 stays 3, Row 2: 8-2×3=2, Row 3: 0+2×3=6")
            else:
                st.error(f"❌ Try again! Correct answers: 3, 2, 6")

    st.markdown("---")

    # Problem 3
    st.subheader("Problem 3: Interpret the Solution")

    final_data = {
        'x₁': [1, 0, 0],
        'x₂': [0, 1, 0],
        's₁': [0.5, 0.5, 2],
        's₂': [-0.5, 0.5, 1],
        'RHS': [2, 3, 13]
    }
    final_df = pd.DataFrame(final_data, index=['x₁', 'x₂', 'z'])
    st.dataframe(final_df, use_container_width=True)

    with st.form("problem3"):
        st.markdown("What is the optimal solution?")
        col1, col2, col3 = st.columns(3)
        with col1:
            x1_ans = st.number_input("x₁ = ", value=0.0)
        with col2:
            x2_ans = st.number_input("x₂ = ", value=0.0)
        with col3:
            z_ans = st.number_input("z = ", value=0.0)

        submitted3 = st.form_submit_button("Check Answer")
        if submitted3:
            if abs(x1_ans - 2) < 0.01 and abs(x2_ans - 3) < 0.01 and abs(z_ans - 13) < 0.01:
                st.success("✅ Correct! Basic variables x₁=2 and x₂=3 are read from the RHS. z=13 is the optimal value.")
            else:
                st.error("❌ Try again! Read the basic variable values from the RHS column.")

    st.markdown("---")

    st.info("""
    ### 📝 Summary of the Tableau Pivot Method

    1. **Convert** the LP to standard form by adding slack variables
    2. **Set up** the initial tableau with slack variables as basic variables
    3. **Select pivot column**: Most negative entry in z-row (entering variable)
    4. **Select pivot row**: Minimum ratio test (leaving variable)
    5. **Pivot**: Make pivot element = 1, then eliminate other entries in pivot column
    6. **Repeat** steps 3-5 until no negative entries in z-row
    7. **Read solution**: Basic variables from RHS, non-basic variables = 0
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    Created with Streamlit | Tableau Pivot Method Tutorial
    </div>
    """,
    unsafe_allow_html=True
)
