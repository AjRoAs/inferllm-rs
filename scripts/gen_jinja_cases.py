"""Writes tests/data/jinja.json: small templates and what Jinja2 prints for them, with the settings and
the `tojson` of transformers' chat templates.

Usage: python scripts/gen_jinja_cases.py   (needs jinja2)
"""

import json
from pathlib import Path

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

EXPRESSIONS = r"""
bos_token
missing
none
true
[true, none, 1, 1.0, 'a', "it's", '"\'', 'a\nb\t\\', missing]
{'a': 1, 'b': [1, 2], 3: none}
{'a': 1, 'a': 2}
(1,)
(1, 2)
()
1e20
1e-7
123456789.125
0.0001
1.5e300
-0.0
1_000
7 // 2
-7 // 2
7 // -2
-7 % 3
7 % -3
7.5 % 2
-7.5 // 2
7 / 2
2 ** 10
2 ** -1
1 + 2 * 3 - 4
(1 + 2) * 3
-2 ** 2
'a' ~ 1 ~ none ~ true ~ 1.5 ~ [1]
'ab' * 3
[1] * 2 + [3]
'a' 'b'
'\x41\u00e9\q'
1 < 2 < 3
1 < 2 > 5
1 == 1.0
true == 1
'1' == 1
[1, 'a'] == [1, 'a']
{'a': 1} == {'a': 1.0}
(1,) == [1]
none == missing
missing == missing2
'a' < 'b'
[1, 2] < [1, 3]
'b' in 'abc'
2 in [1, 2]
'a' not in {'a': 1}
1 in {1: 2}
not 1 == 2
not true and false
0 or 'x'
'' and 'x'
1 if false
1 if false else 2 if false else 3
'abc'[0]
'abc'[-1]
'abc'[5]
'añb'[1]
'abcdef'[1:4]
'abcdef'[::-1]
'abcdef'[-2:]
'abcdef'[4:1:-1]
'abcdef'[:-10]
[1, 2, 3, 4][1:]
[1, 2, 3, 4][::2]
[1, 2, 3, 4][-3:-1]
(1, 2, 3)[1:]
{'a': {'b': 3}}.a.b
{'a': 1}['a']
{'a': 1}['z']
{'items': 1}['items']
{'a': 1}.items() | list
{'items': 1}.items is defined
{'a': 1, 'b': 2}.keys() | list
{'a': 1, 'b': 2}.values() | list
{'a': 1}.get('a')
{'a': 1}.get('b')
{'a': 1}.get('b', 'c')
messages[0].role
messages[0]['content']
messages | length
messages[-1].content
messages[5] is defined
[3, 1, 2] | sort
['b', 'A', 'c'] | sort
['b', 'A', 'c'] | sort(case_sensitive=true)
[3, 1, 2] | sort(reverse=true) | join('-')
[{'n': 2}, {'n': 1}] | sort(attribute='n')
{'b': 1, 'A': 2} | dictsort
{'b': 1, 'A': 2} | dictsort(by='value', reverse=true)
[1, 2, 3] | sum
[{'n': 2}, {'n': 1}] | sum(attribute='n')
[1, 3, 2] | max
[1, 3, 2] | min
[1, 2, 1] | unique | list
['a', 'A'] | unique | list
[1, 2] | first
[1, 2] | last
[] | first
[1, 2] | reverse | list
'abc' | reverse
'abc' | list
{'a': 1} | list
{'a': 1} | items | list
[1, 2] | join
[1, none, 'a'] | join(', ')
[{'n': 'x'}, {'n': 'y'}] | join('+', attribute='n')
[{'n': {'m': 1}}] | map(attribute='n.m') | list
[{'n': 1}, {}] | map(attribute='n', default=0) | list
['a', 'b'] | map('upper') | list
['a', 'b'] | map('replace', 'a', 'z') | list
[0, 1, 2] | select | list
none | selectattr('a') | list
none | map('upper') | list
[0, 1, 2] | reject('odd') | list
[1, 2, 3] | select('>', 1) | list
[{'r': 'a'}, {'r': 'b'}] | selectattr('r', 'equalto', 'a') | list
[{'r': 'a'}, {'r': 'b'}] | rejectattr('r', 'in', ['a']) | list
[{'r': 'a'}, {}] | selectattr('r', 'defined') | list
[{'r': 1}, {'r': 0}] | selectattr('r') | list
'  a b  ' | trim
'xxaxx' | trim('x')
' a ' | trim | length
'hello wORLD' | capitalize
'hello wORLD-foo' | title
"they're bill's" .title()
'aXa' | upper
'aXa' | lower
'aaa' | replace('a', 'b', 2)
12 | replace(1, 'x')
12 | string | length
'12' | int + 1
'x' | int
'x' | int(-1)
'3.9' | int
3.9 | int
-3.9 | int
' 7 ' | int
'1.5' | float
'x' | float
2.5 | round
3.14159 | round(2)
2.1 | round(0, 'ceil')
-3 | abs
missing | default('x')
'' | default('x')
'' | default('x', true)
none | default('x')
missing | d
missing | length
'<a & "b">' | e
'a\nb\n\nc' | indent
'a\nb\n\nc' | indent(2, true)
'a\nb\n\nc' | indent(2, blank=true)
'a\nb' | indent('> ')
'%s-%d' | format('a', 3)
{'b': [1, 'é<>&\'"\n'], 'a': none, 'c': true, 'd': 1.0} | tojson
{'b': 1, 'a': {}} | tojson(indent=2, sort_keys=true)
[[], [1, [2]]] | tojson(indent=4)
'é😀' | tojson(ensure_ascii=true)
[1, 2] | tojson(separators=(',', ':'))
{1: 2, none: 3} | tojson
'a,b,c'.split(',')
'a,b,c'.split(',', 1)
'a,b,c'.rsplit(',', 1)
' a  b '.split()
' a  b c '.split(none, 1)
'a</think>b'.split('</think>')[-1].lstrip('\n')
''.split(',')
'a\nb\n'.splitlines()
'  a '.strip() ~ '|'
'  a '.lstrip() ~ '|'
'  a '.rstrip() ~ '|'
'xyaxy'.strip('yx')
'abc'.startswith('ab')
'abc'.startswith(('x', 'a'))
'abc'.endswith('c')
'abcb'.replace('b', 'x')
'abcb'.replace('b', 'x', 1)
'abc'.replace('', '-')
'abcb'.find('b')
'abcb'.rfind('b')
'abc'.find('z')
'añbñ'.rfind('ñ')
'abcb'.count('b')
'abc'.index('c')
', '.join(['a', 'b'])
'12'.isdigit()
'1a'.isdigit()
'ab'.isalpha()
'a1'.isalnum()
'AB1'.isupper()
'ab1'.islower()
' '.isspace()
'abc'.removeprefix('a').removesuffix('c')
[1, 2, 1].count(1)
[1, 2, 1].index(2)
'{} {}'.format(1, 'a')
'{1} {0} {x}'.format(1, 'a', x=none)
'{{}} {:>5}|{:<5}|{:^5}|{:*^5}'.format('a', 'b', 'c', 'd')
'{:05d} {:.2f} {:,} {:x} {:+d}'.format(42, 3.14159, 1234567, 255, 5)
'{:03} {:5} {:.1%}'.format(7, 8, 0.256)
'%05.1f|%5s|%-5s|%%|%x' % (3.14159, 'a', 'b', 255)
'%s' % 'a'
'%s' % [1]
1 is odd
2 is even
9 is divisibleby 3
9 is divisibleby(3)
'a' is string
1 is number
true is number
1 is integer
1.0 is float
true is boolean
{} is mapping
[] is mapping
[] is iterable
'a' is iterable
missing is iterable
1 is iterable
{} is sequence
none is none
missing is none
missing is defined
missing is undefined
0 is false
false is false
true is true
false is sameas false
0 is sameas false
none is sameas none
'a' is in ['a']
'a' is not in ['a']
1 is eq 1
2 is gt 1
'A' is upper
range is callable
missing is not defined and true
range(3) | list
range(1, 10, 3) | list
range(3, 0, -1) | list
dict(a=1, b=2)
dict({'a': 1}, b=2)
namespace(a=1).a
namespace(a=1).b is defined
1, 2
[1, 2,]
{'a': 1,}
('a' if true else 'b') ~ 'c'
{'a': {'b': {}}}
messages[0].content.upper()[0]
(messages | first).role
not messages
- 3 | abs
"a" if messages is defined and messages | length > 0 else "b"
""".strip("\n").split("\n")

BLOCKS = [
    "{% for x in [1, 2, 3] %}{{ loop.index }}{{ loop.index0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.revindex }}{{ loop.revindex0 }},{% endfor %}",
    "{% for x in [1, 2, 3] %}{{ loop.previtem }}<{{ x }}>{{ loop.nextitem }} {% endfor %}",
    "{% for x in [1, 2, 3] %}{% if loop.previtem is defined and loop.nextitem is defined %}{{ x }}{% endif %}{% endfor %}",
    "{% for x in [] %}a{% else %}b{% endfor %}",
    "{% for x in missing %}a{% else %}b{% endfor %}",
    "{% for x in [1, 2, 3, 4] if x % 2 == 0 %}{{ x }}/{{ loop.length }} {% endfor %}",
    "{% for x in [1, 2, 3, 4] if x > 9 %}{{ x }}{% else %}none{% endfor %}",
    "{% for k, v in {'a': 1, 'b': 2}.items() %}{{ k }}={{ v }};{% endfor %}",
    "{% for k in {'a': 1, 'b': 2} %}{{ k }}{% endfor %}",
    "{% for i, (a, b) in [(1, (2, 3))] %}{{ i }}{{ a }}{{ b }}{% endfor %}",
    "{% for c in 'añ' %}{{ c }}.{% endfor %}",
    "{% for x in 1, 2 %}{{ x }}{% endfor %}",
    "{% for x in range(9) %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 5 %}{% break %}{% endif %}{{ x }}{% endfor %}",
    "{% for x in [1, 2] %}{% for y in [3, 4] %}{{ loop.index }}{% break %}{% endfor %}{{ loop.index }}{% endfor %}",
    "{% set x = 1 %}{% for i in [1] %}{% set x = 2 %}{{ x }}{% endfor %}{{ x }}",
    "{% for i in [1, 2] %}{{ x is defined }}{% set x = 1 %}{% endfor %}",
    "{% if true %}{% set x = 5 %}{% endif %}{{ x }}",
    "{% set ns = namespace(n=0) %}{% for i in [1, 2] %}{% set ns.n = ns.n + i %}{% endfor %}{{ ns.n }}",
    "{% set a, b = 1, 2 %}{{ a }}{{ b }}",
    "{% set a = 1, 2 %}{{ a }}",
    "{% set x %}a{{ 1 + 1 }}{% endset %}{{ x | length }}{{ x }}",
    "{% set x = namespace(a=[1]) %}{% set y = x.a %}{% set x.a = x.a + [2] %}{{ y }}{{ x.a }}",
    "{% if 0 %}a{% elif '' %}b{% elif 1 %}c{% else %}d{% endif %}",
    "{% if missing %}a{% else %}b{% endif %}",
    "{% macro f(a, b=2, c=a) %}[{{ a }}{{ b }}{{ c }}]{% endmacro %}{{ f(1) }}{{ f(1, c=4) }}{{ f(b=1, a=0) }}{{ f() }}",
    "{% macro f(n) %}{% if n > 0 %}{{ n }}{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(5) }}",
    "{% macro f() %}{{ messages[0].role }}{{ y }}{% endmacro %}{% set y = 3 %}{{ f() }}",
    "{% macro f() %} a {% endmacro %}{{ f() | trim }}{{ f().strip() ~ '|' }}",
    "{% macro f(x) %}{% set x = 9 %}{{ x }}{% endmacro %}{% set x = 1 %}{{ f(2) }}{{ x }}",
    "{% macro f() %}{% for i in [1, 2] %}{{ i }}{% endfor %}{% endmacro %}{% for i in [7] %}{{ f() }}{{ i }}{% endfor %}",
    # What a macro sees is where it was written, not where it is called.
    "{% for i in [1, 2] %}{% macro f() %}{{ i }}{% set i = 9 %}{{ i }}{% endmacro %}{{ f() }}{{ i }}{% endfor %}",
    "{% macro f(x) %}{{ x }}{{ i }}{{ y }}{% endmacro %}{% set y = 7 %}{% for i in [1, 2] %}{{ f(i) }}{% endfor %}",
    "{% macro f(x) %}{% macro g() %}{{ x }}{% endmacro %}{{ g() }}{% if x %}{{ f(x - 1) }}{% endif %}{{ g() }}{% endmacro %}{{ f(2) }}",
    "{% macro f(t) %}<{{ t }}>{{ caller() }}</{{ t }}>{% endmacro %}{% call f('b') %} hi {{ messages[0].role }}{% endcall %}",
    "{% macro f() %}{{ caller(1) }}{{ caller(2, b=3) }}{% endmacro %}{% call(a, b='z') f() %}[{{ a }}{{ b }}]{% endcall %}",
    "{% macro f(x) %}{{ caller(x) }}{{ x }}{% endmacro %}{% for x in [1, 2] %}{% call(y) f(x * 10) %}{{ x }}{{ y }}{{ loop.index }} {% endcall %}{% endfor %}",
    "{% macro f() %}{% if caller is defined and caller %}yes {{ caller() }}{% else %}no{% endif %}{% endmacro %}{{ f() }}{% call f() %}a{% endcall %}{{ f() }}",
    "{% macro f() %}({{ caller() }}){% endmacro %}{% macro g() %}{% set c = caller %}{% call f() %}{{ c() }}{% endcall %}{% endmacro %}{% call g() %}x{% endcall %}",
    "{% macro f() %}{% for i in range(3) %}{{ caller(i) }}{% endfor %}{% endmacro %}\n  {% call(i) f() %}\n  - {{ i }}\n  {% endcall %}\nend",
    "{% macro f(caller=none) %}{{ caller is none }}{% endmacro %}{{ f() }}{% call f() %}a{% endcall %}",
    "{% macro f() %}{{ caller() | upper }}{% endmacro %}{% call f() %}{% set x = 'a' %}{{ x }}{% endcall %}{{ x is defined }}",
    "{% for x in [[1, [2, 3]], 4] recursive %}{% if x is iterable %}({{ loop(x) }}){% else %}{{ x }}@{{ loop.depth }}{{ loop.depth0 }}{{ loop.index }} {% endif %}{% endfor %}",
    "{% for x in [{'n': 'a', 'c': [{'n': 'b'}, {'n': 'c', 'c': [{'n': 'd'}]}]}] recursive %}\n{{ '  ' * loop.depth0 }}- {{ x.n }}\n{{ loop(x.c) if x.c }}\n{%- else %}\nempty\n{% endfor %}",
    "{% for x in [1, 2, [3, 4, [6]]] if x is not number or x % 2 == 0 recursive %}{{ x if x is number else loop(x) }},{% else %}none{% endfor %}",
    "{% for k, v in {'a': {'b': {'c': 1}}}.items() recursive %}{{ k }}{% if v is mapping %}.{{ loop(v.items()) }}{% endif %}{% endfor %}",
    "{% for x in [[1, 2, 3], [4]] recursive %}{% if x is number %}{% if x == 2 %}{% break %}{% endif %}{{ x }}{% else %}{% set up = loop %}{% for y in [0] %}{{ up(x) }}{{ up.index }}{% endfor %}{% endif %}{% endfor %}",
    "{% for x in [1] %}{{ loop.depth }}{{ loop.depth0 }}{{ loop is callable }}{% endfor %}",
    "{% filter upper %}a{{ 'b' }}{% endfilter %}c",
    "{% filter replace('a', 'x') | upper %}abc{% endfilter %}",
    "a{# comment {{ x }} #}b",
    "a\n{# comment #}\nb",
    "a  {#- comment -#}  b",
    # Whitespace: trim_blocks and lstrip_blocks.
    "a\n  {% if true %}\n  b\n  {% endif %}\nc\n",
    "a\n  {%- if true -%}\n  b\n  {%- endif -%}\nc\n",
    "a\n  {%+ if true %}\n  b\n  {%+ endif %}\nc",
    "a {% if true %} b {% endif %} c",
    "{% if true %}  {% if true %}x{% endif %}{% endif %}",
    "{% if true %}\n  {% if true %}\n  x\n  {% endif %}\n{% endif %}\n",
    "  {% if true %}x{% endif %}\n\n",
    "a\n\n{{ 1 }}\n\nb\n\n",
    "a\n  {{ 1 }}\n  b",
    "a\n  {{- 1 -}}\n  b",
    "{% for x in [1, 2] %}\n  - {{ x }}\n{% endfor %}\nend",
    "{%- for x in [1, 2] -%}\n  - {{ x }}\n{%- endfor -%}\nend",
    "{% set x = 1 -%}\n\n   {% if x %}y{% endif %}",
    "{{ 1 }}\n{% if true +%}\nx{% endif %}",
    "a\r\n{% if true %}\r\nb{% endif %}\r\n",
    "\t{% if true %}\n\tx{% endif %}",
    "{ {a} } {'x'} {% if true %}%}{% endif %} }}",
    "{{ '}}' }}{{ '%}' }}{{ {'a': {'b': 1}}['a']['b'] }}{{{'a': 1}['a']}}",
    "{{ messages[0]['role'] + '\\n' + messages[0]['content'] }}",
    "{%- set x = {'a': [\n  1,\n  2,\n]} -%}{{ x }}",
    "{%- if messages[0].role == 'user' and\n  messages | length == 1 -%} ok {%- endif -%}",
]


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
env.filters["tojson"] = tojson
variables = dict(messages=[{"role": "user", "content": "hi"}], bos_token="<s>", tools=None, documents=None,
                 add_generation_prompt=True)
cases = []
for source in ["{{ " + e + " }}" for e in EXPRESSIONS] + BLOCKS:
    cases.append([source, env.from_string(source).render(**variables)])
out = Path(__file__).parent.parent / "tests/data/jinja.json"
out.parent.mkdir(exist_ok=True)
out.write_text("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n")
print(len(cases), "cases")
