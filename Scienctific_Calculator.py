# streamlit_scientific_calculator.py
# Scientific calculator for deployment on share.streamlit.io (single-file Streamlit app)
# Features:
# - Safe expression evaluation using ast
# - Trig functions with Degree/Radian toggle
# - Standard math functions: +, -, *, /, **, %, sqrt, factorial, log, ln, exp, abs, etc.
# - Memory (M+, M-, MR, MC) and history
# - Keyboard-friendly text input and clickable function buttons
# - Copy / export history

import streamlit as st
import math
import ast
import operator as op
from typing import Any

st.set_page_config(page_title="Scientific Calculator", layout="centered")

# ----------------------- Safe evaluator -----------------------
# Based on parsing Python AST and allowing only safe nodes and a whitelist

# Allowed operators mapping
_allowed_operators = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
    ast.FloorDiv: op.floordiv,
}

# We'll provide trig wrappers that respect degrees/radians mode
class FunctionRegistry:
    def __init__(self, degrees: bool):
        self.deg = degrees

    def _maybe_deg(self, fn):
        # returns a function that converts degrees to radians if deg mode
        if not self.deg:
            return fn

        def wrapped(x):
            return fn(math.radians(x))

        return wrapped

    def _maybe_deg_inv(self, fn):
        # for inverse trig: output in degrees if deg mode
        if not self.deg:
            return fn

        def wrapped(x):
            return math.degrees(fn(x))

        return wrapped

    def registry(self):
        r = {
            # trig
            'sin': self._maybe_deg(math.sin),
            'cos': self._maybe_deg(math.cos),
            'tan': self._maybe_deg(math.tan),
            'asin': self._maybe_deg_inv(math.asin),
            'acos': self._maybe_deg_inv(math.acos),
            'atan': self._maybe_deg_inv(math.atan),
            'sinh': math.sinh,
            'cosh': math.cosh,
            'tanh': math.tanh,
            # logs
            'log': lambda x, base=10: math.log(x, base),
            'ln': math.log,
            'log10': math.log10,
            # arithmetic helpers
            'sqrt': math.sqrt,
            'abs': abs,
            'fact': math.factorial,
            'factorial': math.factorial,
            'exp': math.exp,
            'pow': pow,
            # constants
            'pi': math.pi,
            'e': math.e,
        }
        return r


def _eval(node: ast.AST, funcs: dict) -> Any:
    """Recursively evaluate an AST node using only allowed operators and functions."""
    if isinstance(node, ast.Expression):
        return _eval(node.body, funcs)

    if isinstance(node, ast.Num):  # type: ignore[attr-defined]
        return node.n

    if isinstance(node, ast.Constant):  # py3.8+: constants (numbers only)
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")

    if isinstance(node, ast.BinOp):
        left = _eval(node.left, funcs)
        right = _eval(node.right, funcs)
        op_type = type(node.op)
        if op_type in _allowed_operators:
            return _allowed_operators[op_type](left, right)
        raise ValueError(f"Operator {op_type} not allowed")

    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand, funcs)
        op_type = type(node.op)
        if op_type in _allowed_operators:
            return _allowed_operators[op_type](operand)
        raise ValueError(f"Unary operator {op_type} not allowed")

    if isinstance(node, ast.Call):
        # allow calling functions from funcs mapping only
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls allowed")
        fname = node.func.id
        if fname not in funcs:
            raise ValueError(f"Function '{fname}' is not allowed")
        func = funcs[fname]
        args = [_eval(a, funcs) for a in node.args]
        # support keyword args like base=2 for log(x, base=2)
        kwargs = {kw.arg: _eval(kw.value, funcs) for kw in node.keywords}
        return func(*args, **kwargs)

    if isinstance(node, ast.Name):
        if node.id in funcs:
            return funcs[node.id]
        raise ValueError(f"Name '{node.id}' is not allowed")

    if isinstance(node, ast.Expr):
        return _eval(node.value, funcs)

    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def safe_eval(expr: str, degrees: bool = False) -> Any:
    """Safely evaluate a mathematical expression string.

    - Supports numbers, + - * / ** % // unary +/-, parentheses
    - Supports whitelisted functions from FunctionRegistry
    - Raises ValueError on any unsafe construct
    """
    try:
        parsed = ast.parse(expr, mode='eval')
    except Exception as e:
        raise ValueError(f"Syntax error: {e}")

    # Ensure AST contains only allowed nodes
    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda, ast.ClassDef,
                             ast.FunctionDef, ast.Attribute, ast.Subscript, ast.Assign)):
            raise ValueError("Disallowed expression element")

    funcs = FunctionRegistry(degrees).registry()
    return _eval(parsed, funcs)

# ----------------------- Streamlit UI -----------------------

st.title("🔬 Scientific Calculator")
st.caption("Safe expression evaluation | Degree/Radian toggle | Memory & History")

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'memory' not in st.session_state:
    st.session_state.memory = 0.0
if 'last_result' not in st.session_state:
    st.session_state.last_result = None

col_deg, col_input, col_actions = st.columns([1, 6, 2])
with col_deg:
    deg_mode = st.checkbox('Degrees', value=False, help='Toggle degree mode for trig functions')
with col_input:
    expr = st.text_input('Expression', value='', placeholder='e.g. 2*sin(30) + log(32,2) - 3**2', key='expr_input')
with col_actions:
    calc = st.button('Calculate')
    clear = st.button('Clear')

# Quick function buttons
st.write('Common functions:')
funcs_row1 = st.columns(6)
btns = ['sin(', 'cos(', 'tan(', 'asin(', 'acos(', 'atan(']
for c, b in zip(funcs_row1, btns):
    if c.button(b):
        st.session_state.expr_input += b

funcs_row2 = st.columns(6)
btns2 = ['ln(', 'log(', 'log10(', 'sqrt(', 'fact(', 'exp(']
for c, b in zip(funcs_row2, btns2):
    if c.button(b):
        st.session_state.expr_input += b

# Memory buttons
mcol1, mcol2, mcol3, mcol4 = st.columns(4)
if mcol1.button('M+'):  # add last result to memory
    if st.session_state.last_result is not None:
        st.session_state.memory += float(st.session_state.last_result)
if mcol2.button('M-'):
    if st.session_state.last_result is not None:
        st.session_state.memory -= float(st.session_state.last_result)
if mcol3.button('MR'):
    st.session_state.expr_input += str(st.session_state.memory)
if mcol4.button('MC'):
    st.session_state.memory = 0.0

# Evaluate
output = None
error = None
if clear:
    st.session_state.expr_input = ''
    output = None

if calc or (expr and st.session_state.get('auto_calc', False)):
    user_expr = st.session_state.expr_input.strip()
    if user_expr == '':
        error = 'Please enter an expression.'
    else:
        try:
            res = safe_eval(user_expr, degrees=deg_mode)
            output = res
            st.session_state.last_result = res
            # add to history
            st.session_state.history.insert(0, (user_expr, res))
            # keep history length reasonable
            st.session_state.history = st.session_state.history[:50]
        except Exception as e:
            error = str(e)

# Results area
st.markdown('---')
res_col1, res_col2 = st.columns([3, 1])
with res_col1:
    if error:
        st.error(f"Error: {error}")
    elif output is not None:
        st.success(f"Result: {output}")
    else:
        st.info('Enter an expression and press Calculate')
with res_col2:
    if st.session_state.last_result is not None:
        st.write('Last:', st.session_state.last_result)
    st.write('Memory:', st.session_state.memory)

# History and export
st.markdown('---')
st.subheader('History (most recent first)')
if st.session_state.history:
    for i, (e, r) in enumerate(st.session_state.history):
        c1, c2, c3 = st.columns([5, 2, 1])
        c1.write(f"**{e}**")
        c2.write(f"{r}")
        if c3.button('Use', key=f'use_{i}'):
            st.session_state.expr_input = e
        if c3.button('Del', key=f'del_{i}'):
            st.session_state.history.pop(i)
            st.experimental_rerun()

    # export history as text
    if st.button('Copy history to clipboard'):
        export_text = '\n'.join([f"{e} = {r}" for e, r in st.session_state.history])
        st.write('Select and copy the history below:')
        st.code(export_text)
else:
    st.write('No history yet.')

# Helpful examples
st.markdown('---')
st.markdown('**Examples:** `2+3*4`, `3**2 + sqrt(16)`, `sin(30) + cos(60)` (use Degrees toggle), `log(8,2)`, `ln(2)`, `fact(5)`, `pi*2`')

# Footer with deployment notes
st.markdown('---')
st.caption('Built with Streamlit — copy this file into a GitHub repo and deploy on share.streamlit.io')

# ----------------------- End of file -----------------------
