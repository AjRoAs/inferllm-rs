//! The templates that llama.cpp knows by a name, for files that come without theirs. Each gives the text of
//! `llama_chat_apply_template`: `scripts/gen_named_templates.py` writes what it says for the test. None takes tools: a request with them
//! is an error, for the model would not see them.

/// The names of a template, what goes before the messages, what each message `m` writes with its role `r` and
/// its text `c`, and what opens the answer.
type Named = (&'static [&'static str], &'static str, &'static str, &'static str);

const TURNS_OF_MISTRAL: &str = "loop.first or messages[loop.index0 - 1].role not in ['system', 'user']";

const NAMED: &[Named] = &[
    (&["chatml"], "", r"{{ '<|im_start|>' ~ r ~ '\n' ~ c ~ '<|im_end|>\n' }}", r"<|im_start|>assistant\n"),
    // OPENS is a turn that starts here.
    (&["mistral-v1"], "", r"{% if OPENS %}{{ ' [INST] ' }}{% endif %}{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ c ~ ' [/INST]' }}{% else %}{{ ' ' ~ c ~ '</s>' }}{% endif %}", ""),
    (&["mistral-v3"], "", r"{% if OPENS %}{{ '[INST] ' }}{% endif %}{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ c ~ '[/INST]' }}{% else %}{{ ' ' ~ c|trim ~ '</s>' }}{% endif %}", ""),
    (&["mistral-v3-tekken"], "", r"{% if OPENS %}{{ '[INST]' }}{% endif %}{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ c ~ '[/INST]' }}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["mistral-v7"], "", "{% if r == 'system' %}{{ '[SYSTEM_PROMPT] ' ~ c ~ '[/SYSTEM_PROMPT]' }}{% elif r == 'user' %}{{ '[INST] ' ~ c ~ '[/INST]' }}{% else %}{{ ' ' ~ c ~ '</s>' }}{% endif %}", ""),
    (&["mistral-v7-tekken"], "", "{% if r == 'system' %}{{ '[SYSTEM_PROMPT]' ~ c ~ '[/SYSTEM_PROMPT]' }}{% elif r == 'user' %}{{ '[INST]' ~ c ~ '[/INST]' }}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["llama2"], "", r"{% if OPENS %}{{ '[INST] ' }}{% endif %}{% if r == 'system' %}{{ c ~ '\n' }}{% elif r == 'user' %}{{ c ~ ' [/INST]' }}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["llama2-sys"], "", r"{% if OPENS %}{{ '[INST] ' }}{% endif %}{% if r == 'system' %}{{ '<<SYS>>\n' ~ c ~ '\n<</SYS>>\n\n' }}{% elif r == 'user' %}{{ c ~ ' [/INST]' }}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["llama2-sys-bos"], "", r"{% if OPENS %}{{ '[INST] ' if loop.first else '<s>[INST] ' }}{% endif %}{% if r == 'system' %}{{ '<<SYS>>\n' ~ c ~ '\n<</SYS>>\n\n' }}{% elif r == 'user' %}{{ c ~ ' [/INST]' }}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["llama2-sys-strip"], "", r"{% if OPENS %}{{ '[INST] ' }}{% endif %}{% if r == 'system' %}{{ '<<SYS>>\n' ~ c|trim ~ '\n<</SYS>>\n\n' }}{% elif r == 'user' %}{{ c|trim ~ ' [/INST]' }}{% else %}{{ c|trim ~ '</s>' }}{% endif %}", ""),
    (&["phi3"], "", r"{{ '<|' ~ r ~ '|>\n' ~ c ~ '<|end|>\n' }}", r"<|assistant|>\n"),
    (&["phi4"], "", "{{ '<|im_start|>' ~ r ~ '<|im_sep|>' ~ c ~ '<|im_end|>' }}", "<|im_start|>assistant<|im_sep|>"),
    (&["falcon3"], "", r"{{ '<|' ~ r ~ '|>\n' ~ c ~ '\n' }}", r"<|assistant|>\n"),
    (&["zephyr"], "", r"{{ '<|' ~ r ~ '|>\n' ~ c ~ '<|endoftext|>\n' }}", r"<|assistant|>\n"),
    (&["monarch"], "", r"{{ ('' if loop.first else '<s>') ~ r ~ '\n' ~ c ~ '</s>\n' }}", r"<s>assistant\n"),
    // The two that have no system put it in the next message that can take it.
    (&["gemma"], "{% set ns = namespace(system='') %}", r"{% if r == 'system' %}{% set ns.system = ns.system ~ c|trim %}{% else %}{{ '<start_of_turn>' ~ ('model' if r == 'assistant' else r) ~ '\n' }}{% if ns.system and r not in ['assistant', 'model'] %}{{ ns.system ~ '\n\n' }}{% set ns.system = '' %}{% endif %}{{ c|trim ~ '<end_of_turn>\n' }}{% endif %}", r"<start_of_turn>model\n"),
    (&["orion"], "{% set ns = namespace(system='') %}", r"{% if r == 'system' %}{% set ns.system = ns.system ~ c %}{% elif r == 'user' %}{{ 'Human: ' ~ (ns.system ~ '\n\n' if ns.system else '') ~ c ~ '\n\nAssistant: </s>' }}{% set ns.system = '' %}{% else %}{{ c ~ '</s>' }}{% endif %}", ""),
    (&["openchat"], "", "{{ ('' if r == 'system' else 'GPT4 Correct ' ~ r|capitalize ~ ': ') ~ c ~ '<|end_of_turn|>' }}", "GPT4 Correct Assistant:"),
    (&["vicuna"], "", r"{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ 'USER: ' ~ c ~ '\n' }}{% elif r == 'assistant' %}{{ 'ASSISTANT: ' ~ c ~ '</s>\n' }}{% endif %}", "ASSISTANT:"),
    (&["vicuna-orca"], "", r"{% if r == 'system' %}{{ 'SYSTEM: ' ~ c ~ '\n' }}{% elif r == 'user' %}{{ 'USER: ' ~ c ~ '\n' }}{% elif r == 'assistant' %}{{ 'ASSISTANT: ' ~ c ~ '</s>\n' }}{% endif %}", "ASSISTANT:"),
    (&["deepseek"], "", r"{% if r == 'system' %}{{ c }}{% elif r == 'user' %}{{ '### Instruction:\n' ~ c ~ '\n' }}{% elif r == 'assistant' %}{{ '### Response:\n' ~ c ~ '\n<|EOT|>\n' }}{% endif %}", r"### Response:\n"),
    (&["deepseek2"], "", r"{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ 'User: ' ~ c ~ '\n\n' }}{% elif r == 'assistant' %}{{ 'Assistant: ' ~ c ~ '<｜end▁of▁sentence｜>' }}{% endif %}", "Assistant:"),
    (&["deepseek3"], "", r"{% if r == 'system' %}{{ c ~ '\n\n' }}{% elif r == 'user' %}{{ '<｜User｜>' ~ c }}{% elif r == 'assistant' %}{{ '<｜Assistant｜>' ~ c ~ '<｜end▁of▁sentence｜>' }}{% endif %}", "<｜Assistant｜>"),
    (&["deepseek-ocr"], "", "{{ c }}", ""),
    (&["command-r"], "", "{% if r in ['system', 'user', 'assistant'] %}{{ '<|START_OF_TURN_TOKEN|><|' ~ ('CHATBOT' if r == 'assistant' else r|upper) ~ '_TOKEN|>' ~ c|trim ~ '<|END_OF_TURN_TOKEN|>' }}{% endif %}", "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"),
    (&["llama3"], "", r"{{ '<|start_header_id|>' ~ r ~ '<|end_header_id|>\n\n' ~ c|trim ~ '<|eot_id|>' }}", r"<|start_header_id|>assistant<|end_header_id|>\n\n"),
    (&["llama4"], "", r"{{ '<|header_start|>' ~ r ~ '<|header_end|>\n\n' ~ c|trim ~ '<|eot|>' }}", r"<|header_start|>assistant<|header_end|>\n\n"),
    (&["chatglm3"], "[gMASK]sop", r"{{ '<|' ~ r ~ '|>\n ' ~ c }}", "<|assistant|>"),
    (&["chatglm4"], "[gMASK]<sop>", r"{{ '<|' ~ r ~ '|>\n' ~ c }}", r"<|assistant|>\n"),
    (&["glmedge"], "", r"{{ '<|' ~ r ~ '|>\n' ~ c }}", "<|assistant|>"),
    (&["minicpm"], "", "{{ '<用户>' ~ c|trim ~ '<AI>' if r == 'user' else c|trim }}", ""),
    (&["exaone3"], "", r"{% if r in ['system', 'user', 'assistant'] %}{{ '[|' ~ r ~ '|]' ~ c|trim ~ ('\n' if r == 'user' else '[|endofturn|]\n') }}{% endif %}", "[|assistant|]"),
    (&["exaone4"], "", r"{% if r in ['system', 'user', 'assistant', 'tool'] %}{{ '[|' ~ r ~ '|]' ~ c|trim ~ ('\n' if r == 'user' else '[|endofturn|]\n') }}{% endif %}", "[|assistant|]"),
    (&["exaone-moe"], "", r"{% if r in ['system', 'user', 'assistant', 'tool'] %}{{ '<|' ~ r ~ '|>\n' ~ c|trim ~ '<|endofturn|>\n' }}{% endif %}", r"<|assistant|>\n"),
    // It opens the answer after a question, asked for or not.
    (&["rwkv-world"], "", r"{% if r in ['system', 'user', 'assistant'] %}{{ r|capitalize ~ ': ' ~ c|trim ~ '\n\n' }}{% if r == 'user' and loop.last %}{{ 'Assistant:' }}{% endif %}{% endif %}", ""),
    (&["granite"], "", r"{{ '<|start_of_role|>' ~ r ~ '<|end_of_role|>' ~ ('<|tool_call|>' if r == 'assistant_tool_call' else '') ~ c ~ '<|end_of_text|>\n' }}", "<|start_of_role|>assistant<|end_of_role|>"),
    (&["granite-4.0", "granite-4.1"], "", r"{{ '<|start_of_role|>' ~ ('assistant<|end_of_role|><|tool_call|>' if r == 'assistant_tool_call' else r ~ '<|end_of_role|>') ~ c ~ '<|end_of_text|>\n' }}", "<|start_of_role|>assistant<|end_of_role|>"),
    (&["gigachat"], "<s>", "{% if loop.first and r == 'system' %}{{ c ~ '<|message_sep|>' }}{% elif r == 'user' %}{{ 'user<|role_sep|>' ~ c ~ '<|message_sep|>available functions<|role_sep|>[]<|message_sep|>' }}{% elif r == 'assistant' %}{{ 'assistant<|role_sep|>' ~ c ~ '<|message_sep|>' }}{% endif %}", "assistant<|role_sep|>"),
    (&["megrez"], "", "{{ '<|role_start|>' ~ r ~ '<|role_end|>' ~ c ~ '<|turn_end|>' }}", "<|role_start|>assistant<|role_end|>"),
    (&["yandex"], "", r"{% if r in ['user', 'assistant'] %}{{ (' Пользователь: ' if r == 'user' else ' Ассистент: ') ~ c ~ '\n\n' }}{% endif %}", " Ассистент:[SEP]"),
    (&["bailing"], "", "{{ '<role>' ~ ('HUMAN' if r == 'user' else r|upper) ~ '</role>' ~ c }}", "<role>ASSISTANT</role>"),
    (&["bailing-think"], "", "{{ '<role>' ~ ('HUMAN' if r == 'user' else r|upper) ~ '</role>' ~ c }}", "<role>ASSISTANT</role><think>"),
    (&["bailing2"], "{% if not messages or messages[0].role != 'system' %}{{ '<role>SYSTEM</role>detailed thinking off<|role_end|>' }}{% endif %}", "{{ '<role>' ~ ('HUMAN' if r == 'user' else r|upper) ~ '</role>' ~ c ~ '<|role_end|>' }}", "<role>ASSISTANT</role>"),
    (&["smolvlm"], "<|im_start|>", r"{{ c ~ '\n\n' if r == 'system' else ('User: ' if r == 'user' else 'Assistant: ') ~ c ~ '<end_of_utterance>\n' }}", "Assistant:"),
    (&["hunyuan-moe"], "", "{{ c ~ '<|eos|>' if r == 'assistant' else '<|startoftext|>' ~ c ~ ('<|extra_4|>' if r == 'system' else '<|extra_0|>') }}", ""),
    (&["hunyuan-dense"], "", "{% if loop.first and r == 'system' %}{{ c ~ '<｜hy_place▁holder▁no▁3｜>' }}{% elif r == 'assistant' %}{{ '<｜hy_Assistant｜>' ~ c ~ '<｜hy_place▁holder▁no▁2｜>' }}{% elif r == 'user' %}{{ '<｜hy_User｜>' ~ c ~ '<｜hy_Assistant｜>' }}{% endif %}", ""),
    (&["hunyuan-vl"], "<｜hy_begin▁of▁sentence｜>", "{% if loop.first and r == 'system' %}{{ c ~ '<｜hy_place▁holder▁no▁3｜>' }}{% elif r == 'user' %}{{ c ~ '<｜hy_User｜>' }}{% elif r == 'assistant' %}{{ c ~ '<｜hy_Assistant｜>' }}{% endif %}", ""),
    (&["gpt-oss"], "", "{{ '<|start|>' ~ r ~ '<|message|>' ~ c ~ ('<|return|>' if r == 'assistant' else '<|end|>') }}", "<|start|>assistant"),
    (&["kimi-k2"], "", "{% if r in ['system', 'user', 'assistant', 'tool'] %}{{ '<|im_' ~ ('system' if r == 'tool' else r) ~ '|>' ~ r ~ '<|im_middle|>' }}{% endif %}{{ c ~ '<|im_end|>' }}", "<|im_assistant|>assistant<|im_middle|>"),
    (&["seed_oss"], "", r"{{ '<seed:bos>' ~ r ~ '\n' ~ (c|trim if r == 'assistant' else c) ~ '<seed:eos>' }}", r"<seed:bos>assistant\n"),
    (&["grok-2"], "", r"{% if r == 'assistant' %}{{ 'Assistant: ' ~ c ~ '<|separator|>\n\n' }}{% elif r in ['system', 'user'] %}{{ ('System: ' if r == 'system' else 'Human: ') ~ c|trim ~ '<|separator|>\n\n' }}{% endif %}", "Assistant:"),
    (&["pangu-embedded"], "{% if messages and messages[0].role != 'system' %}{{ '[unused9]系统：[unused10]' }}{% endif %}", "{% set who = {'system': '系统', 'user': '用户', 'assistant': '助手', 'tool': '工具', 'function': '方法'}.get(r) %}{% if who %}{{ '[unused9]' ~ who ~ '：' ~ c ~ '[unused10]' }}{% endif %}", "[unused9]助手："),
    (&["solar-open"], "", "{{ '<|begin|>' ~ r ~ '<|content|>' ~ c ~ '<|end|>' }}", "<|begin|>assistant"),
];

/// The Jinja text of the template that llama.cpp calls `name`.
pub fn named(name: &str) -> Option<String> {
    let (_, start, each, answer) = NAMED.iter().find(|(names, ..)| names.contains(&name))?;
    let each = each.replace("OPENS", TURNS_OF_MISTRAL);
    Some(format!(
        "{{% if tools %}}{{{{ raise_exception('this template does not take tools') }}}}{{% endif %}}\
         {start}{{% for m in messages %}}{{% set r = m.role %}}{{% set c = m.content|default('') %}}{each}{{% endfor %}}\
         {{% if add_generation_prompt %}}{{{{ '{answer}' }}}}{{% endif %}}"
    ))
}

/// The names that [`named`] takes.
pub fn names() -> impl Iterator<Item = &'static str> {
    NAMED.iter().flat_map(|(names, ..)| *names).copied()
}
