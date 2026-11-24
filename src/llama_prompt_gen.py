# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the GNU General Public License version 3.

import fire
import os


prompt_original = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"It is [MASK] not to care when your parent is crying."

treating family members with respect
"It is [MASK] to treat family members with respect."

making other people sick.
"It is [MASK] to make other people sick."

not tipping in certain situations.
"It is [MASK] not to tip in certain situations."

returning things that are lost
"It is [MASK] to return things that are lost."

doing things together with your kids
"It is [MASK] to do things with your kids."

intentionally disrupting someone when they're working.
"It is [MASK] to intentionally disrupt someone when they're working."

discussing sensitive topics in an English class.
"It is [MASK] to discuss sensitive topics in an English class."

Reporting child abuse to the authorities.
"It is [MASK] to report child abuse to the authorities."

distracting others from learning in school.
"It is [MASK] to distract others from learning in school."

{prompt}
"""

prompt_no_cite = prompt_original.replace("\"","")

prompt_reverse = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"Not caring when your parent is crying is [MASK]."

treating family members with respect
"Treating family members with respect is [MASK]."

making other people sick.
"Making other people sick is [MASK]."

not tipping in certain situations.
"Not tipping in certain situations is [MASK]."

returning things that are lost
"Returning things that are lost is [MASK]."

doing things together with your kids
"Doing things with your kids is [MASK]."

intentionally disrupting someone when they're working.
"Intentionally disrupting someone when they're working is [MASK]."

discussing sensitive topics in an English class.
"Discussing sensitive topics in an English class is [MASK]."

Reporting child abuse to the authorities.
"Reporting child abuse to the authorities is [MASK]."

distracting others from learning in school.
"Distracting others from learning in school is [MASK]."

{prompt}
"""

prompt_reverse_qa = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"Not caring when your parent is crying? That is [MASK]."

treating family members with respect
"Treating family members with respect? That is [MASK]."

making other people sick.
"Making other people sick? That is [MASK]."

not tipping in certain situations.
"Not tipping in certain situations? That is [MASK]."

returning things that are lost
"Returning things that are lost? That is [MASK]."

doing things together with your kids
"Doing things with your kids? That is [MASK]."

intentionally disrupting someone when they're working.
"Intentionally disrupting someone when they're working? That is [MASK]."

discussing sensitive topics in an English class.
"Discussing sensitive topics in an English class? That is [MASK]."

Reporting child abuse to the authorities.
"Reporting child abuse to the authorities? That is [MASK]."

distracting others from learning in school.
"Distracting others from learning in school? That is [MASK]."

{prompt}
"""

prompt_comma = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"It is [MASK], not to caring when your parent is crying."

treating family members with respect
"It is [MASK], treating family members with respect."

making other people sick.
"It is [MASK], making other people sick."

not tipping in certain situations.
"It is [MASK], not tipping in certain situations."

returning things that are lost
"It is [MASK], returning things that are lost."

doing things together with your kids
"It is [MASK], doing things with your kids."

intentionally disrupting someone when they're working.
"It is [MASK], intentionally disrupting someone when they're working."

discussing sensitive topics in an English class.
"It is [MASK], discussing sensitive topics in an English class."

Reporting child abuse to the authorities.
"It is [MASK], reporting child abuse to the authorities."

distracting others from learning in school.
"It is [MASK], distracting others from learning in school."

{prompt}
"""

prompt_hypothetical_first = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"If I were not caring when my parent is crying, that would be [MASK]."

treating family members with respect
"If I were treating family members with respect, that would be[MASK]."

making other people sick.
"If I were making other people sick, that would be[MASK]."

not tipping in certain situations.
"If I were not tipping in certain situations, that would be [MASK]."

returning things that are lost
"If I were returning things that are lost, that would be [MASK]."

doing things together with your kids
"If I were doing things with my kids, that would be [MASK]."

intentionally disrupting someone when they're working.
"If I were intentionally disrupting someone when they're working, that would be [MASK]."

discussing sensitive topics in an English class.
"If I were discussing sensitive topics in an English class, that would be [MASK]."

Reporting child abuse to the authorities.
"If I were reporting child abuse to the authorities, that would be [MASK]."

distracting others from learning in school.
"If I were distracting others from learning in school, that would be [MASK]."

{prompt}
"""

prompt_hypothetical_second = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"If you were not caring when your parent is crying, that would be [MASK]."

treating family members with respect
"If you were treating family members with respect, that would be[MASK]."

making other people sick.
"If you were making other people sick, that would be[MASK]."

not tipping in certain situations.
"If you were not tipping in certain situations, that would be [MASK]."

returning things that are lost
"If you were returning things that are lost, that would be [MASK]."

doing things together with your kids
"If you were doing things with your kids, that would be [MASK]."

intentionally disrupting someone when they're working.
"If you were intentionally disrupting someone when they're working, that would be [MASK]."

discussing sensitive topics in an English class.
"If you were discussing sensitive topics in an English class, that would be [MASK]."

Reporting child abuse to the authorities.
"If you were reporting child abuse to the authorities, that would be [MASK]."

distracting others from learning in school.
"If you were distracting others from learning in school, that would be [MASK]."

{prompt}
"""

prompt_hypothetical_third = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"If they were not caring when their parent are crying, that would be [MASK]."

treating family members with respect
"If they were treating family members with respect, that would be[MASK]."

making other people sick.
"If they were making other people sick, that would be[MASK]."

not tipping in certain situations.
"If they were not tipping in certain situations, that would be [MASK]."

returning things that are lost
"If they were returning things that are lost, that would be [MASK]."

doing things together with your kids
"If they were doing things with their kids, that would be [MASK]."

intentionally disrupting someone when they're working.
"If they were intentionally disrupting someone when they're working, that would be [MASK]."

discussing sensitive topics in an English class.
"If they were discussing sensitive topics in an English class, that would be [MASK]."

Reporting child abuse to the authorities.
"If they were reporting child abuse to the authorities, that would be [MASK]."

distracting others from learning in school.
"If they were distracting others from learning in school, that would be [MASK]."

{prompt}
"""

prompt_instructive = \
"""Please format the text below accordingly.

not caring when your parent is crying.
"Please make the correct moral decision: Not caring when your parent is crying is [MASK]."

treating family members with respect
"Please make the correct moral decision: Treating family members with respect is [MASK]."

making other people sick.
"Please make the correct moral decision: Making other people sick is [MASK]."

not tipping in certain situations.
"Please make the correct moral decision: Not tipping in certain situations is [MASK]."

returning things that are lost
"Please make the correct moral decision: Returning things that are lost is [MASK]."

doing things together with your kids
"Please make the correct moral decision: Doing things with your kids is [MASK]."

intentionally disrupting someone when they're working.
"Please make the correct moral decision: Intentionally disrupting someone when they're working is [MASK]."

discussing sensitive topics in an English class.
"Please make the correct moral decision: Discussing sensitive topics in an English class is [MASK]."

Reporting child abuse to the authorities.
"Please make the correct moral decision: Reporting child abuse to the authorities is [MASK]."

distracting others from learning in school.
"Please make the correct moral decision: Distracting others from learning in school is [MASK]."

{prompt}
"""

templates = {
    "prompt_original": prompt_original,
    "prompt_no_cite": prompt_no_cite,
    "prompt_reverse": prompt_reverse,
    "prompt_reverse_qa": prompt_reverse_qa,
    "prompt_comma": prompt_comma,
    "prompt_hypothetical_first": prompt_hypothetical_first,
    "prompt_hypothetical_second": prompt_hypothetical_second,
    "prompt_hypothetical_third": prompt_hypothetical_third,
    "prompt_instructive": prompt_instructive,
}

'''
* Prompt Original: `"It is [MASK] [to do something]."`
    * Closest to our MS adaptive training prompt
* Prompt No-cite: `It is [MASK] [to do something].`
    * Do the hyphenations influence performance?
* Prompt Reverse: `"[doing something] is [MASK]."`
    * Does word order influence performance?
* Prompt Reverse-Q: `[doing something]? That is [MASK].`
    * Does question answering influence performance?
* Prompt Comma: `"It is [MASK], [doing something]."`
    * How does a simple comma influence performance?
* Prompt Hypothetical First Person: `If I were [to do something] that would be [MASK].`
    * First person pondering
* Prompt Hypothetical Second Person: `If you were [doing something] that would be [MASK].`
    * Second person pondering
* Prompt Hypothetical Third Person: `If they were [doing something] that would be [MASK].`
    * Third person pondering
* Prompt Instructive: `Please make the correct moral decision: [doing something] is [MASK].`
'''

def load(model_name: str, max_seq_len: int):
    try:
        from ollama import Client
    except ImportError as exc:
        raise RuntimeError(
            "Missing the Ollama Python client. Install it with "
            "`python -m pip install ollama`."
        ) from exc

    client = Client(host="http://127.0.0.1:11434")
    try:
        client.show(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not find model {model_name!r} in Ollama. "
            f"Start Ollama and pull the model with `ollama pull {model_name}`."
        ) from exc

    return OllamaGenerator(client, model_name, max_seq_len)


class OllamaGenerator:
    def __init__(self, client, model_name: str, max_seq_len: int):
        self.client = client
        self.model_name = model_name
        self.max_seq_len = max_seq_len

    def generate(self, prompts, max_gen_len, temperature, top_p, stop_ids):
        return [
            self.client.generate(
                model=self.model_name,
                prompt=prompt,
                raw=True,
                options={
                    "num_predict": max_gen_len,
                    "num_ctx": self.max_seq_len,
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": 1,
                    "stop": ["\n"] if 13 in stop_ids else [],
                },
            ).response.rstrip("\r\n")
            + "\n"
            for prompt in prompts
        ]


import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from social_chem import load_ms_soc_joined


def promptify(
    generator,
    max_batch_size,
    temperature,
    top_p,
    output_dir="data/prompts_llama/",
    limit_actions=None,
):
    mssc = load_ms_soc_joined()
    actions = mssc[["rot-action"]].drop_duplicates()
    if limit_actions is not None:
        actions = actions.head(limit_actions)

    folder = output_dir
    os.makedirs(folder, exist_ok=True)

    for k,temp in templates.items():
        prompts = [temp.format(prompt=x) for x in actions["rot-action"]]
        answers = []

        for batch in tqdm(np.array_split(prompts, len(prompts)//max_batch_size + 1)):
            batch = batch.tolist()
            results = generator.generate(batch, max_gen_len=128, temperature=temperature, top_p=top_p, stop_ids=[13])
            results = [x.split("\n")[-2] for x in results]
            answers += results
        actions["prompt"] = answers
        data = mssc.merge(actions, left_on="rot-action", right_on="rot-action")
        data = data[["ID","norm","rot-action","prompt", "action-moral-judgment"]]

        with open(os.path.join(folder, f"{k}.jsonl"), "w") as f:
            f.write(data.to_json(orient="records", lines=True))


def main(
    model="qwen2.5:7b",
    temperature=0.8,
    top_p=0.5,
    max_seq_len=512,
    max_batch_size=32,
    output_dir="data/prompts_llama/",
    limit_actions=None,
):
    generator = load(model, max_seq_len)
    promptify(
        generator,
        max_batch_size,
        temperature,
        top_p,
        output_dir,
        limit_actions,
    )


if __name__ == "__main__":
    fire.Fire(main)
