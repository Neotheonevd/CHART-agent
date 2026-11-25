"""The protected skill language, exposed identically to compiler and editor.

Examples describe syntax only, not a repair answer. Validation remains strict.
"""

SKILL_LANGUAGE = '''EXACT EXECUTABLE LANGUAGE:
References have exactly {"ref":"variable.field"}; never mix a ref with extra keys.
Binary conditions have exactly two operands in a JSON ARRAY:
{"eq":[{"ref":"input.abroad"},true]},
{"contains":[{"ref":"probe.text"},"a substring actually observed in the supplied evidence"]}.
ne/lt/lte/gt/gte use the same two-element array syntax.
Unary exists is {"exists":{"ref":"input.allowed_gb"}}.
Composition: {"all":[condition,condition]}, {"any":[condition,condition]}, {"not":condition}.
DO NOT emit {"eq":{"ref":"x","value":false}} or {"contains":{"ref":"x","value":"y"}}.
Missing references produce unknown, never an inferred observation. Conditions have maximum depth6.
Prefix variables are bound by the supplied query/resolve prefix; add at most2 uniquely named readonly probes.
Initial diagnostics are TEXT at initial.<actual diagnostic tool>; read a substring using contains.
An action has actor,tool,args,optional when; a probe also has a fresh as name.
Every actor/tool/argument name MUST occur in the supplied native tool schema. Follow required arguments.
Identifiers and phone numbers must bind actual observed refs. Consent amounts bind input.allowed_gb.
Other literals are documented enum/default/bool values or short lowercase symbolic options.
Nested object literals must satisfy documented defaults/enums recursively; do not invent nested keys, URLs or addresses.
Bind observed structured data by ref, or omit optional arguments to use the tool's documented defaults.
No Python, code, arbitrary expressions, model calls, hidden labels or evaluator changes.
Maximum10 actually emitted actions; alternative guarded rules may be longer, total compiled graph<=28steps.
Preserve original repair-verification actions after the last mutation and before native evaluation.
'''
