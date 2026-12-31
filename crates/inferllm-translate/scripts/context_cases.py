"""Frases es→en que solo se entienden con la anterior: cuántas acierta cada modelo con y sin contexto.

    python scripts/context_cases.py INFERLLM_RS MODELO [opciones de translate]

Cada caso es la línea de antes, la frase, lo que debe aparecer en su traducción y lo que no.
"""

import re
import subprocess
import sys

CASES = [
    ("Mi hermana María volvió ayer de viaje.", "Estaba agotada y se fue a dormir.", r"\bshe\b", r"\bhe\b"),
    ("Mi hermano Pablo volvió ayer de viaje.", "Tenía hambre y se fue a cenar.", r"\bhe\b", r"\bshe\b"),
    ("La doctora Ruiz operó durante seis horas.", "Después llamó a la familia.", r"\bshe\b", r"\bhe\b"),
    ("La reina visitó el hospital.", "Saludó a los pacientes y se marchó pronto.", r"\bshe\b", r"\bhe\b"),
    ("Mis padres viven en el campo.", "Su casa es muy grande.", r"\btheir\b", r"\b(his|her|your)\b"),
    ("Ana compró un coche.", "Su color favorito es el rojo.", r"\bher\b", r"\b(his|its|your)\b"),
    ("Nos sentamos en el parque a descansar.", "El banco estaba mojado.", r"\bbench\b", r"\bbank\b"),
    ("Fui a pedir un préstamo.", "El banco estaba cerrado.", r"\bbank\b", r"\bbench\b"),
    ("El mecánico levantó el coche.", "El gato no aguantó el peso.", r"\bjack\b", r"\bcat\b"),
    ("Estudiamos la anatomía de las aves.", "El pico es muy duro.", r"\b(beak|bill)\b", r"\b(peak|pick)\b"),
    ("Los albañiles rompieron el muro.", "El pico era muy pesado.", r"\bpick(axe|-axe)?\b", r"\b(peak|beak)\b"),
    ("El electricista revisó la linterna.", "La pila estaba gastada.", r"\bbatter(y|ies)\b", r"\b(pile|stack|sink)\b"),
    ("El cerrajero abrió la puerta.", "La llave estaba rota.", r"\bkey\b", r"\b(faucet|tap|wrench)\b"),
    ("El fontanero arregló el lavabo.", "La llave goteaba.", r"\b(faucet|tap|valve)\b", r"\bkey\b"),
    ("Escribí la carta con mi mejor letra.", "La pluma se quedó sin tinta.", r"\bpen\b", r"\bfeather\b"),
    ("El alpinista miró hacia arriba.", "La cima estaba cubierta de nubes y la copa del árbol también.", r"\btop|crown|canopy\b", r"\b(cup|glass)\b"),
]

program, model, *options = sys.argv[1:]
for context in [0, 1]:
    # Cada caso va en su propia ejecución, para que su contexto sea solo el suyo.
    good = []
    for before, text, want, avoid in CASES:
        pair = ["-m", model, "-f", "es", "-t", "en"]
        cmd = [program, "translate", *pair, *["-c", "1"][: 2 * context], *options, f"{before}\n{text}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stderr[-1000:])
        out = r.stdout.strip().split("\n")[-1]
        ok = bool(re.search(want, out, re.I)) and not re.search(avoid, out, re.I)
        good.append(ok)
        print(f"  {'bien' if ok else 'MAL '}  -c {context}  {text}  ->  {out}", flush=True)
    print(f"{model}, --context {context}: {sum(good)} de {len(good)}")
