import os
from flask import Flask, render_template, request

# Resolve templates directory relative to this file so app works
# regardless of the current working directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# Optional numeric validation using NumPy (not required for core algorithm)
try:
    import numpy as np  # type: ignore[reportMissingImports]
    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False


def gauss_jordan_solve(A, b):
    """
    Solves Ax = b using the Gauss Jordan algorithm.
    Returns a tuple (solution_list, steps_list). If the matrix is singular
    returns (None, [error_message]).
    """
    n = len(A)
    # Augment matrix A with vector b
    matrix = [A[i] + [b[i]] for i in range(n)]
    steps = []
    
    # Save initial state
    steps.append({"desc": "Initial Augmented Matrix", "matrix": [row[:] for row in matrix]})
    
    for i in range(n):
        # 1. Partial Pivoting (find max element in current column)
        max_row = max(range(i, n), key=lambda r: abs(matrix[r][i]))
        if abs(matrix[max_row][i]) < 1e-9:
            return None, ["Error: Matrix is singular or has no unique solution."]
            
        if max_row != i:
            matrix[i], matrix[max_row] = matrix[max_row], matrix[i]
            steps.append({"desc": f"Swap Row {i+1} with Row {max_row+1}", "matrix": [row[:] for row in matrix]})
            
        # 2. Normalize Pivot Row
        pivot = matrix[i][i]
        matrix[i] = [val / pivot for val in matrix[i]]
        steps.append({"desc": f"Normalize Row {i+1} by dividing by {round(pivot, 4)}", "matrix": [row[:] for row in matrix]})
        
        # 3. Eliminate other rows
        for j in range(n):
            if i != j:
                factor = matrix[j][i]
                if abs(factor) > 1e-9:
                    matrix[j] = [matrix[j][k] - factor * matrix[i][k] for k in range(n + 1)]
                    steps.append({"desc": f"Eliminate Row {j+1}: R{j+1} -> R{j+1} - ({round(factor, 4)}) * R{i+1}", "matrix": [row[:] for row in matrix]})

    # Extract solution
    solution = [row[-1] for row in matrix]
    return solution, steps

@app.route('/', methods=['GET', 'POST'])
def index():
    solution = None
    steps = None
    error = None
    validation = None
    
    # Default values for inputs (strings so they bind cleanly to form values)
    inputs = {
        'a11': '2', 'a12': '1', 'a13': '-1', 'b1': '8',
        'a21': '-3', 'a22': '-1', 'a23': '2', 'b2': '-11',
        'a31': '-2', 'a32': '1', 'a33': '2', 'b3': '-3'
    }

    if request.method == 'POST':
        try:
            # Parse inputs from form
            A = [
                [float(request.form['a11']), float(request.form['a12']), float(request.form['a13'])],
                [float(request.form['a21']), float(request.form['a22']), float(request.form['a23'])],
                [float(request.form['a31']), float(request.form['a32']), float(request.form['a33'])]
            ]
            b = [float(request.form['b1']), float(request.form['b2']), float(request.form['b3'])]
            
            # Keep form filled with user input
            for key in inputs.keys():
                inputs[key] = request.form[key]
                
            sol, stps = gauss_jordan_solve(A, b)
            if sol is None:
                error = stps[0]
            else:
                solution = [round(x, 4) for x in sol]
                steps = stps
                # Optional validation using NumPy's solver
                if HAS_NUMPY:
                    try:
                        np_sol = np.linalg.solve(np.array(A, dtype=float), np.array(b, dtype=float))
                        np_sol_rounded = [round(float(x), 4) for x in np_sol]
                        diffs = [abs(np_sol_rounded[i] - solution[i]) for i in range(len(solution))]
                        validation = {
                            'available': True,
                            'numpy_solution': np_sol_rounded,
                            'match': max(diffs) < 1e-3,
                            'diffs': diffs
                        }
                    except Exception as e:
                        validation = {'available': True, 'error': str(e)}
        except Exception as e:
            # Log the exception for debugging but show a generic message to users
            app.logger.exception("Error parsing form or computing solution")
            error = "Invalid input data. Please check your numbers."

    return render_template('index.html', inputs=inputs, solution=solution, steps=steps, error=error, validation=validation, has_numpy=HAS_NUMPY)

# Required for local testing
if __name__ == '__main__':
    app.run(debug=True)