"""Versioned single-call prompts; few-shots are frozen training-only examples."""

import json
from dataclasses import dataclass

from bird_eval.schema_card import SchemaCard, compute_text_hash, render_raw_ddl, render_schema_card

ARM2_FEW_SHOT_SOURCES = [
    ("bird_train_00027", "movie_platform"),
    ("bird_train_00086", "retail_complains"),
    ("bird_train_01012", "app_store"),
    ("bird_train_00289", "trains"),
]

MINIMAL_INSTRUCTION = "\n".join(
    [
        "Translate the question into one read-only SQLite query.",
        "Use the supplied database schema.",
        "Follow the runtime evidence when provided.",
        'Return a strict JSON object: {"sql": "..."}.',
        "Include no markdown or additional text.",
    ]
)

SQLITE_RULES = """Translate the question into one read-only SQLite query over the supplied schema.
Follow runtime evidence closely for formulas, denominators, enums, and thresholds; if the question and evidence contradict on a literal filter value, prioritize the question's explicit filter value.
Select ONLY the exact column(s) explicitly requested by the question (do not add extra helper, ID, or aggregate columns, and do not collapse rows with GROUP_CONCAT unless asked).
When evidence maps a concept to multiple columns (e.g., full name = first, last), select them as separate columns rather than concatenating with ||. For singular superlative questions ('which X has the highest/lowest'), use ORDER BY ... LIMIT 1 unless all ties are asked.
Use descriptive table aliases (e.g., p, emp, ord)—never generic T1/T2 aliases—and verify every column belongs to its aliased table. Never substitute a Schema Sample Value for a literal value stated in the question.
Use CAST(... AS REAL) before division to avoid integer truncation.
Quote spaced or hyphenated identifiers with backticks; escape embedded backticks by doubling them.
Clean dirty currency/comma strings before numeric casts, using REPLACE and SUBSTR when supported by the values.
Use SQLite strftime for date parts, with format strings such as '%Y'; do not assume dates are ISO when samples disagree.
Use the documented key relationships for joins. Choose DISTINCT only when the question requires unique entities; account for NULL in comparisons and aggregates.
Return strict JSON {"analysis": "brief table, column, join and evidence mapping", "sql": "..."}, with no markdown."""

FRONTIER_INSTRUCTION = """Write one read-only SQLite query answering the question using the supplied schema and runtime evidence.
Select ONLY the exact column(s) explicitly requested by the question—do not add extra helper, ID, name, or aggregate columns, and do not collapse rows with GROUP_CONCAT unless explicitly requested.
When evidence maps a concept to multiple columns (e.g., full name = first, last), return them as separate columns rather than concatenating with ||. For singular superlative questions ('which X has the highest/lowest'), return one row via ORDER BY ... LIMIT 1 unless ties are explicitly requested.
Respect evidence formulas and filters (if question and evidence contradict on a literal filter value, follow the question), SQLite numeric division and date behavior, quoted identifiers, and NULL/duplicate semantics.
Return only strict JSON {"analysis": "concise grounding in schema and evidence", "sql": "..."}."""

# Each entry is derived from the specified sft_train item, normalized to descriptive table aliases
# so few-shots do not induce T1/T2 column-swap errors on small models.
_FEW_SHOTS = [
    {
        "example_id": "bird_train_00027",
        "db_id": "movie_platform",
        "question": 'Give the percentage of subscribers who rated who rated the movie "G.I. Jane".',
        "evidence": "movie \"G.I. Jane\" refers to movie_title = 'G.I. Jane'; subscribers refers to user_subscriber = 1; percentage refers to DIVIDE(COUNT(user_subscriber = 1),COUNT(user_subscriber))*100",
        "sql": "SELECT CAST(SUM(CASE WHEN lu.user_subscriber = 1 THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(*) FROM ratings AS r INNER JOIN movies AS m ON r.movie_id = m.movie_id INNER JOIN lists_users AS lu ON r.user_id = lu.user_id WHERE m.movie_title = 'G.I. Jane'",
        "difficulty": "unknown",
        "analysis": "Cast the subscriber sum to REAL before division; integer division loses the percentage. Join ratings (r), movies (m) and lists_users (lu) through their IDs.",
    },
    {
        "example_id": "bird_train_00086",
        "db_id": "retail_complains",
        "question": "How many complaints on credit cards in the year 2016 were filed by male clients?",
        "evidence": "credit cards refers to Product = 'Credit card'; 2016 refers to year(Date received) = 2016; male refers to sex = 'Male';",
        "sql": "SELECT COUNT(c.sex) FROM client AS c INNER JOIN events AS e ON c.client_id = e.Client_ID WHERE strftime('%Y', e.`Date received`) = '2016' AND c.sex = 'Male' AND e.Product = 'Credit card'",
        "difficulty": "unknown",
        "analysis": "Use strftime('%Y', e.`Date received`) and the stated sex/product filters; YEAR(...) is not a SQLite built-in.",
    },
    {
        "example_id": "bird_train_01012",
        "db_id": "app_store",
        "question": "What are the top 5 installed free apps?",
        "evidence": "free app refers to price = 0; most installed app refers to MAX(Installs);",
        "sql": "SELECT App FROM playstore WHERE Price = 0 ORDER BY CAST(REPLACE(REPLACE(Installs, ',', ''), '+', '') AS INTEGER) DESC LIMIT 5",
        "difficulty": "unknown",
        "analysis": "Remove commas and the plus sign and cast Installs to INTEGER before sorting; lexical ordering of install strings gives the wrong top five.",
    },
    {
        "example_id": "bird_train_00289",
        "db_id": "trains",
        "question": "Which direction do most of the trains with rectangle-shaped second cars run?",
        "evidence": "most of the trains refers to MAX(count(id)); second cars refers to position = 2",
        "sql": "SELECT t.direction FROM cars AS c INNER JOIN trains AS t ON c.train_id = t.id WHERE c.position = 2 AND c.shape = 'rectangle' GROUP BY t.direction ORDER BY COUNT(t.id) DESC LIMIT 1",
        "difficulty": "unknown",
        "analysis": "Filter the second rectangle car, group by direction and order by train count; MAX(direction) does not identify the majority direction.",
    },
]


@dataclass(frozen=True)
class PromptBundle:
    messages: list[dict[str, str]]
    prompt_version: str
    prompt_hash: str
    require_analysis: bool
    schema_hash: str


def _packet(schema: str, question: str, evidence: str | None) -> str:
    return f"Schema:\n{schema}\n\nQuestion: {question}\nEvidence: {evidence or 'None'}"


def _build(card, question, evidence, version, instruction, analysis=False, raw=False, shots=False):
    messages = [{"role": "system", "content": instruction}]
    if shots:
        for item in _FEW_SHOTS:
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": f"Training example ({item['db_id']}):\nQuestion: {item['question']}\nEvidence: {item['evidence']}",
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {"analysis": item["analysis"], "sql": item["sql"]}, ensure_ascii=False
                        ),
                    },
                ]
            )
    schema = render_raw_ddl(card) if raw else render_schema_card(card)
    messages.append({"role": "user", "content": _packet(schema, question, evidence)})
    digest = compute_text_hash(json.dumps(messages, sort_keys=True, ensure_ascii=False))
    return PromptBundle(messages, version, digest, analysis, compute_text_hash(schema))


def arm0_naive_ddl(card: SchemaCard, question: str, evidence: str | None = None) -> PromptBundle:
    return _build(card, question, evidence, "arm0-v1", MINIMAL_INSTRUCTION, raw=True)


def arm1_schema_card(card: SchemaCard, question: str, evidence: str | None = None) -> PromptBundle:
    return _build(card, question, evidence, "arm1-v1", MINIMAL_INSTRUCTION)


def arm2_prompt_opt(card: SchemaCard, question: str, evidence: str | None = None) -> PromptBundle:
    return _build(card, question, evidence, "arm2-v3", SQLITE_RULES, analysis=True, shots=True)


arm3a_sft_matched = arm2_prompt_opt


def arm3b_sft_compact(card: SchemaCard, question: str, evidence: str | None = None) -> PromptBundle:
    return _build(
        card,
        question,
        evidence,
        "arm3b-v1",
        'Answer using one read-only SQLite query; follow the schema and runtime evidence.\nReturn only strict JSON {"sql": "..."}.',
    )


def arm4_frontier(card: SchemaCard, question: str, evidence: str | None = None) -> PromptBundle:
    return _build(card, question, evidence, "arm4-v3", FRONTIER_INSTRUCTION, analysis=True)


PROMPT_BUILDERS = {
    name: globals()[name]
    for name in (
        "arm0_naive_ddl",
        "arm1_schema_card",
        "arm2_prompt_opt",
        "arm3a_sft_matched",
        "arm3b_sft_compact",
        "arm4_frontier",
    )
}
