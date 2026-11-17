"""Expose the current text-agent proposal hook on the pinned v0.1.2 class.

The old public method appends input, calls the model, appends its response and
returns (response, state). CERI needs the proposal-only hook before appending a
possibly revised response. Extract that exact old body, omit only the final
append, and return the response. Existing native methods/files stay unchanged.
No prompt, model option, action or state evaluator is substituted here.
"""
import ast
from copy import deepcopy
import inspect
import textwrap


def install_text_proposal_hook(agent_class):
    assert not hasattr(agent_class, '_generate_next_message')
    module=inspect.getmodule(agent_class)
    node=ast.parse(textwrap.dedent(inspect.getsource(agent_class.generate_next_message))).body[0]
    assert ast.unparse(node.body[-2])=='state.messages.append(assistant_message)'
    assert ast.unparse(node.body[-1])=='return (assistant_message, state)'
    original=deepcopy(node)
    node.name='_generate_next_message'
    node.returns=ast.Name(id='AssistantMessage',ctx=ast.Load())
    node.body=node.body[:-2]+[ast.Return(value=ast.Name(id='assistant_message',ctx=ast.Load()))]
    namespace=dict(vars(module))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),namespace)
    hook=namespace[node.name]
    setattr(agent_class,node.name,hook)
    return dict(source_method=ast.unparse(original),proposal_hook=ast.unparse(node),
                change='Only expose original proposal before response append; source body otherwise identical.')
