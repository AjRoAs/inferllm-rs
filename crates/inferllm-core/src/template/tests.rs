use super::*;
use serde_json::json;
use std::time::Instant;

fn render(source: &str) -> Result<String> {
    let t = Template::new(source, vec![("bos_token", "<s>".into())])?;
    let messages = json!([{"role": "user", "content": "hi"}]);
    t.render(&messages, &Map::new(), true)
}

/// Written by scripts/gen_jinja_cases.py: `[source, what Jinja2 prints]`, with the settings of
/// transformers.
#[test]
fn renders_as_jinja2() {
    let cases: Vec<(String, String)> =
        serde_json::from_str(include_str!("../../../../tests/data/jinja.json")).unwrap();
    assert!(cases.len() > 100);
    let mut wrong = Vec::new();
    for (source, want) in cases {
        let got = render(&source).unwrap_or_else(|e| e.to_string());
        if got != want {
            wrong.push(format!("{source:?}\n  got  {got:?}\n  want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The template of gpt-oss fails with both a thought and a text in a call.
#[test]
fn calls_of_gpt_oss_keep_the_thought() {
    let source = "{% set a = '<|channel|>analysis<|message|>' %}{% for m in messages %}{{ m.content }}|{{ m.thinking }};{% endfor %}";
    let messages = json!([{"role": "assistant", "content": "a", "reasoning_content": "b", "tool_calls": [{}]},
        {"role": "assistant", "content": "a", "tool_calls": [{}]}]);
    let text = Template::new(source, Vec::new()).unwrap().render(&messages, &Map::new(), true).unwrap();
    assert_eq!(text, "|b;a|;");
}

/// The first templates of LFM2 write only the content.
#[test]
fn calls_of_lfm_go_in_the_text() {
    let source = "{# List of tools: #}{% for m in messages %}{{ m.content }};{% endfor %}";
    let call = |name: &str, input: Json| json!({"function": {"name": name, "arguments": input}});
    let messages = json!([{"role": "user", "content": "a"},
        {"role": "assistant", "content": null, "tool_calls": [call("f", json!({"a": "it's\n", "b": [1, null], "c": true})), call("g", json!({}))]},
        {"role": "assistant", "content": "b", "tool_calls": [call("g", json!({}))]}]);
    let text = Template::new(source, Vec::new()).unwrap().render(&messages, &Map::new(), true).unwrap();
    let calls = r#"<|tool_call_start|>[f(a='it\'s\n', b=[1, null], c=True), g()]<|tool_call_end|>"#;
    assert_eq!(text, format!("a;{calls};b<|tool_call_start|>[g()]<|tool_call_end|>;"));
}

#[test]
fn errors_name_the_line() {
    let e = render("a\nb\n{% if true %}\n{{ raise_exception('no system role') }}{% endif %}");
    let e = e.unwrap_err().to_string();
    assert!(e.contains("line 4: no system role"), "{e}");
    for bad in [
        "{% if %}",
        "{% if x %}",
        "{{ x",
        "{{ 'a }}",
        "{# a",
        "{% endif %}",
        "{{ missing.name }}",
        "{{ 1 / 0 }}",
        "{{ 1 % 0 }}",
        "{{ [].append(1) }}",
        "{{ 'a' + 1 }}",
        "{{ 9223372036854775807 + 1 }}",
        "{{ (-9223372036854775807 - 1) // -1 }}",
        "{{ (-9223372036854775807 - 1) % -1 }}",
        "{{ '%s' % () }}",
        "{% macro f() %}{% endmacro %}{% call f() %}a{% endcall %}",
        "{% macro f() %}{{ caller() }}{% endmacro %}{{ f() }}",
        "{% macro f() %}{{ caller() }}{% endmacro %}{% call f() %}{{ caller() }}{% endcall %}",
        "{% macro f() %}{{ caller(1) }}{% endmacro %}{% call f() %}a{% endcall %}",
        "{% call 1 %}{% endcall %}",
        "{% for x in [[1]] %}{{ loop(x) }}{% endfor %}",
        "{% for x in [1] recursive %}{{ loop(x) }}{% endfor %}",
        "{% for x in [1] recursive %}{{ loop() }}{% endfor %}",
    ] {
        assert!(render(bad).is_err(), "{bad:?}");
    }
    for other in ["{% include 'a' %}", "{% import 'a' as b %}", "{% from 'a' import b %}", "{% extends 'a' %}"] {
        let e = render(other).unwrap_err().to_string();
        assert!(e.contains("names another template"), "{e}");
    }
    let year = render("{{ strftime_now('%Y') }}").unwrap();
    assert!(year.starts_with("20"), "{year}");
}

/// None of these may hang, fill the memory, overflow the stack or read anything outside.
#[test]
fn hostile_templates_fail() {
    // A list with 2^60 elements in 60 steps.
    let twice = |last: &str| {
        format!(
            "{{% set ns = namespace(x=[1]) %}}{{% for i in range(60) %}}\
             {{% set ns.x = [ns.x, ns.x] %}}{{% endfor %}}{last}"
        )
    };
    let grow = |step: &str| {
        format!(
            "{{% set ns = namespace(x='aaaaaaaa') %}}{{% for i in range(99) %}}\
             {{% set ns.x = {step} %}}{{% endfor %}}{{{{ ns.x | length }}}}"
        )
    };
    let mut all: Vec<String> = [
        "{{ ns.x }}",
        "{{ ns.x | tojson }}",
        "{{ ns.x ~ '' }}",
        "{{ ns.x | string }}",
        "{{ ns.x | join }}",
        "{{ '%s' % (ns.x,) }}",
        "{{ '{}'.format(ns.x) }}",
        "{% set a = ns.x %}{% set ns.x = [1] %}{% for i in range(60) %}\
         {% set ns.x = [ns.x, ns.x] %}{% endfor %}{{ a == ns.x }}",
        "{{ ns.x | list | unique }}",
        "{{ ns.x is eq ns.x }}",
        "{{ ns.x in [ns.x] }}",
        "{{ [ns.x, ns.x] | sort }}",
        "{{ {'a': ns.x} | dictsort(by='value') }}",
        "{{ [ns.x].index(ns.x) }}",
        "{{ ns.x | replace('1', '2') }}",
    ]
    .map(twice)
    .to_vec();
    all.extend(
        [
            "ns.x ~ ns.x",
            "ns.x + ns.x",
            "ns.x * 9",
            "ns.x.replace('a', 'aaaaaaaa')",
            "ns.x | replace('', ns.x)",
            "'{0}{0}'.format(ns.x)",
            "'%s%s' % (ns.x, ns.x)",
            "ns.x | indent(1000, true) | replace(' ', '\\n')",
            "ns.x.join([ns.x, ns.x, ns.x])",
            "ns.x | list | join(ns.x)",
            "ns.x | tojson | tojson",
        ]
        .map(grow),
    );
    let around =
        |open: &str, middle: &str, close: &str| open.repeat(90000) + middle + &close.repeat(90000);
    let spin = "{% for a in range(9999) %}{% for b in range(9999) %}{% for c in range(9999) %}";
    all.push(format!("{spin}{}", "{% endfor %}".repeat(3)));
    all.push(format!("{{{{ {} }}}}", around("(", "1", ")")));
    all.push(format!("{{{{ {} }}}}", around("[", "1", "]")));
    all.push(format!("{{{{ {} }}}}", around("1+", "1", "")));
    all.push(format!("{{{{ {} }}}}", around("-", "1", "")));
    all.push(format!("{{{{ {} }}}}", around("not ", "1", "")));
    all.push(format!("{{{{ {} }}}}", around("", "x", "|e")));
    all.push(format!("{{{{ {} }}}}", around("", "x", ".y")));
    all.push(format!("{{% set {} = 1 %}}", around("(", "a", ")")));
    all.push(around("{% if 1 %}", "", "{% endif %}"));
    all.push(around("{% call f() %}", "", "{% endcall %}"));
    all.extend(
        [
            "{% set ns = namespace(x=[1]) %}{% for i in range(90000) %}\
             {% set ns.x = [ns.x] %}{% endfor %}",
            "{% set ns = namespace() %}{% set ns.x = ns %}",
            "{% set ns = namespace() %}{% set ns.x = [ns] %}",
            "{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}",
            "{% macro f(x) %}{{ [[[(1 + f(x))]]] }}{% endmacro %}{{ f(1) }}",
            "{% macro f(x) %}{{ f(x) }}{{ f(x) }}{% endmacro %}{{ f(1) }}",
            "{% for x in [1] recursive %}{{ loop([1]) }}{% endfor %}",
            "{% for x in [1] recursive %}{{ loop([1, 2]) }}{{ loop([1, 2]) }}{% endfor %}",
            "{% macro f() %}{% call f() %}{{ caller() }}{% endcall %}{{ caller() }}{% endmacro %}{{ f() }}",
            "{% macro f(n) %}{{ caller(n) }}{% endmacro %}{% macro g(n) %}{% call(m) f(n) %}{{ g(m) }}{{ g(m) }}{% endcall %}{% endmacro %}{{ g(1) }}",
            "{{ range(1000000000) | length }}",
            "{{ range(-9223372036854775807, 9223372036854775807) | length }}",
            "{{ 'a' * 9999999999 }}",
            "{{ [1] * 9999999999 }}",
            "{{ 'a' * 9223372036854775807 }}",
            "{{ '%9999999999d' % 1 }}{{ strftime_now('%99999999999d') }}",
            "{% include '/etc/passwd' %}",
            "{% import '/etc/passwd' as x %}",
            "{% extends '/etc/passwd' %}",
            "{{ ''.__class__.__mro__ }}",
            "{{ range.__globals__['os'] }}",
            "{{ open('/etc/passwd') }}",
        ]
        .map(String::from),
    );
    for source in all {
        let start = Instant::now();
        let shown: String = source.chars().take(200).collect();
        assert!(render(&source).is_err(), "{shown}");
        let took = start.elapsed().as_secs();
        assert!(took < 10, "{shown}: {took} s");
    }
}

/// Written by scripts/gen_named_templates.py: the conversations, and by the name of each template what llama.cpp makes
/// of them, without and with the start of an answer.
#[test]
fn named_as_llama() {
    let all: Json = serde_json::from_str(include_str!("../../../../tests/data/named_templates.json")).unwrap();
    let want = all["templates"].as_object().unwrap();
    let known: std::collections::BTreeSet<&str> = names().collect();
    assert_eq!(known, want.keys().map(String::as_str).collect());
    for (name, texts) in want {
        let template = Template::of(name, Vec::new()).unwrap();
        for (messages, texts) in all["conversations"].as_array().unwrap().iter().zip(texts.as_array().unwrap()) {
            for (answer, text) in [false, true].into_iter().zip(texts.as_array().unwrap()) {
                assert_eq!(template.render(messages, &Map::new(), answer).unwrap(), text.as_str().unwrap(), "{name}: {messages}");
            }
        }
        let tools = Map::from_iter([("tools".to_string(), json!([{}]))]);
        assert!(template.render(&json!([]), &tools, true).is_err_and(|e| e.to_string().contains("does not take tools")));
    }
    assert!(Template::of("llama9", Vec::new()).is_err_and(|e| e.to_string().contains("llama4")));
}
