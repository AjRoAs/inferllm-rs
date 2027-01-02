//! `inferllm-rs translate`: its options and what they do.

use crate::{Glossary, Options, Protector, Translator, Warning, serve};
use forja::{DType, Setup};
use std::io::{Read, Write};
use std::path::PathBuf;

const HELP: &str = "\
Traduce texto sin conexión con OPUS-MT, Hy-MT2, Index-Translate o MADLAD-400.

    inferllm-rs translate --from es --to en \"Hola, mundo.\"
    inferllm-rs translate --from en --to es -i entrada.txt -o salida.txt
    cat entrada.txt | inferllm-rs translate --from es --to en
    inferllm-rs translate serve [-d ID] [--dtype TIPO] [--quant FORMATO]
    inferllm-rs translate list [DIR...]

serve deja el modelo en memoria y lee trabajos en JSON de la entrada estándar; list escribe en JSON
los modelos que hay en DIR. Para traducir una de esas dos palabras: inferllm-rs translate ... -- serve

  -f, --from IDIOMA     idioma del texto (es, en...)
  -t, --to IDIOMA       idioma de la traducción
  -i, --input ARCHIVO   texto UTF-8 que traducir; sin él ni texto, la entrada estándar
  -o, --output ARCHIVO  dónde escribir; sin él, la salida estándar
  -k, --keep TÉRMINO    marca o nombre que no se traduce; se puede repetir
  -g, --glossary G      término con traducción obligatoria, 'red=grid', o un archivo con uno por línea;
                        se puede repetir
  -c, --context N       da al modelo las N líneas anteriores para que entienda cada una
                        (solo Hy-MT2 e Index-Translate)
      --join-lines      une las líneas seguidas de un párrafo (texto cortado a un ancho fijo)
      --sentences       una frase por línea, tal como sale del modelo: sin separar ni proteger nada
  -m, --model DIR       directorio del modelo o archivo GGUF, o su nombre dentro del de modelos;
                        por defecto opus-mt-IDIOMA-IDIOMA
      --models DIR      directorio de modelos; por defecto $TRANSLATE_RS_MODELS o
                        ~/.local/share/translate-rs
  -d, --device ID       cpu (por defecto), cuda:0, gpu:0 (Vulkan, Metal, DX12), hip:0... o best
      --devices         lista los dispositivos y termina
      --dtype TIPO      f32 (por defecto), f16 o bf16: tipo de los pesos y de los productos
      --quant FORMATO   pesos cuantizados: q8_0, q4_k, iq4_xs, nf4... PATRÓN=FORMATO decide para los
                        nombres que encajan: q4_k,shared=q8_0
      --fast            lo mismo que --quant q8_0: más rápido en CPU, con alguna palabra distinta
      --beams N         haces de la búsqueda; por defecto los del modelo (4 en OPUS-MT, 1 en los demás)
      --batch N         frases a la vez; por defecto 8 en CPU y 32 en GPU (16 con MADLAD-400)
      --threads N       hilos de CPU
  -h, --help            esta ayuda
";

/// A number that the translation lacks, for the user.
pub(crate) fn told(w: &Warning) -> String {
    format!("falta el número {} en la traducción: {:?} -> {:?}", w.number, w.source, w.translation)
}

fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TRANSLATE_RS_MODELS") {
        return dir.into();
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default();
    PathBuf::from(home).join(".local/share/translate-rs")
}

/// `term=translation`, or a file with one in each line.
fn read_glossary(value: &str) -> Result<Vec<(String, String)>, String> {
    let path = std::path::Path::new(value);
    if !path.is_file() {
        let pair = Glossary::pair(value);
        return pair
            .map(|p| vec![p])
            .ok_or_else(|| format!("--glossary: {value:?} no es un archivo ni término=traducción"));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{value}: {e}"))?;
    Glossary::parse(&text).map_err(|line| format!("{value}, línea {line}: se espera término = traducción"))
}

/// Runs the command with `args`, those after its name.
pub fn run(mut args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let (mut from, mut to, mut input, mut output, mut model) = (None, None, None::<PathBuf>, None::<PathBuf>, None);
    let mut models = models_dir();
    let (mut beams, mut batch, mut threads) = (None::<usize>, None::<usize>, None::<usize>);
    let (mut keep, mut words, mut join_lines, mut raw) = (Vec::new(), Vec::new(), false, false);
    let (mut glossary, mut context) = (Vec::new(), 0);
    let mut fast = false;
    // `-d` is `--device` here; forja takes the rest of its options.
    let own = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args[..own].iter_mut().filter(|a| *a == "-d").for_each(|a| *a = "--device".into());
    let mut setup = Setup::from_args(&mut args)?;
    match args.first().map(String::as_str) {
        Some("serve") if args.len() == 1 => return serve::serve(&setup),
        Some("serve") => return Err(format!("serve: sobra {}", args[1]).into()),
        Some("list") if args.len() == 1 => return serve::list(&[models]),
        Some("list") => return serve::list(&args[1..].iter().map(PathBuf::from).collect::<Vec<_>>()),
        _ => {}
    }
    let mut args = args.into_iter();
    let mut only_text = false;
    while let Some(arg) = args.next() {
        if only_text || !arg.starts_with('-') || arg == "-" {
            words.push(arg);
            continue;
        }
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name.to_string(), Some(value.to_string())),
            _ => (arg, None),
        };
        let mut value = || inline.clone().or_else(|| args.next()).ok_or_else(|| format!("{name} necesita un valor"));
        let number = |v: String| match v.parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("{name}: {v:?} no es un número mayor que 0")),
        };
        match name.as_str() {
            "--" => only_text = true,
            "-f" | "--from" => from = Some(value()?),
            "-t" | "--to" => to = Some(value()?),
            "-i" | "--input" => input = Some(value()?.into()),
            "-o" | "--output" => output = Some(value()?.into()),
            "-k" | "--keep" => keep.push(value()?),
            "-g" | "--glossary" => glossary.extend(read_glossary(&value()?)?),
            "-c" | "--context" => context = number(value()?)?,
            "-m" | "--model" => model = Some(value()?),
            "--models" => models = value()?.into(),
            "--beams" => beams = Some(number(value()?)?),
            "--batch" => batch = Some(number(value()?)?),
            "--threads" => threads = Some(number(value()?)?),
            "--join-lines" => join_lines = true,
            "--sentences" => raw = true,
            "--fast" => fast = true,
            "--devices" => {
                for d in forja::Device::list() {
                    println!("{:12} {}", d.id, d.name);
                }
                return Ok(());
            }
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            _ => return Err(format!("opción desconocida: {name} (ver --help)").into()),
        }
    }
    let from = from.ok_or("falta --from (ver --help)")?;
    let to = to.ok_or("falta --to (ver --help)")?;
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global()?;
    }

    let named = match (&input, words.is_empty()) {
        (Some(_), false) => return Err("hay texto y --input: solo uno de los dos".into()),
        (Some(path), true) => Some(std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?),
        (None, _) => None,
    };
    let text = match named {
        Some(bytes) => bytes,
        None if !words.is_empty() => words.join(" ").into_bytes(),
        None => {
            let mut bytes = Vec::new();
            std::io::stdin().read_to_end(&mut bytes)?;
            bytes
        }
    };
    let text = String::from_utf8(text)
        .map_err(|e| format!("la entrada no es UTF-8 (octeto {})", e.utf8_error().valid_up_to()))?;

    let model = model.unwrap_or_else(|| format!("opus-mt-{from}-{to}"));
    let dir = Some(models.join(&model)).filter(|d| d.exists()).unwrap_or_else(|| PathBuf::from(&model));
    if !dir.exists() {
        let models = models.display();
        return Err(
            format!("no está el modelo {model} en {models}; crates/inferllm-translate/scripts/download-models.sh baja los de es y en").into()
        );
    }
    if fast {
        setup.recipe = setup.recipe.quantize(DType::Q8_0)?;
    }
    let mut translator = Translator::open(&dir, &from, &to, &setup)?;
    if let Some(n) = beams {
        translator.search.beams = n;
    }
    if let Some(n) = batch {
        translator.batch = n;
    }
    let mut result = if raw {
        let lines: Vec<&str> = text.lines().collect();
        translator.sentences(&lines)?.join("\n")
    } else {
        let options =
            Options { protector: Protector::new(keep), glossary: Glossary::new(glossary), context, join_lines };
        let out = translator.translate(&text, &options)?;
        for w in &out.warnings {
            eprintln!("aviso: {}", told(w));
        }
        out.text
    };
    if output.is_none() && !result.ends_with('\n') {
        result.push('\n');
    }
    match output {
        Some(path) => std::fs::write(&path, result).map_err(|e| format!("{}: {e}", path.display()))?,
        None => std::io::stdout().write_all(result.as_bytes())?,
    }
    Ok(())
}
