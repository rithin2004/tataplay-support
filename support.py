import json
import re
from pathlib import Path
from typing import Literal, Optional

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm

outputs = Path("outputs")
outputs.mkdir(exist_ok=True)

hello = [{"role": "user", "content": "Hello there"}]
payload = llm_client.build_payload(hello, 0.0, 300)

mock_llm.reset()
response = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=payload)
print("no Authorization header:", response.status_code)
mock_llm.reset()
headers = llm_client.build_headers("demo-key")
response = mock_llm.post(mock_llm.URL + "/wrong", headers=headers, json=payload)
print("wrong URL:", response.status_code)

mock_llm.reset()
llm_client.reset_stats()
try:
    llm_client.call_llm([])
except ValueError as error:
    print(error)
print("requests sent:", llm_client.stats["posts"])

mock_llm.reset()
llm_client.reset_stats()
short_text = llm_client.call_llm(hello, max_tokens=3)
print("max_tokens=3 reply:", short_text, "| finish_reason:", llm_client.stats["last_finish_reason"])

mock_llm.reset()
print("asked alone:", llm_client.call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
print("with history:", llm_client.call_llm([{"role": "user", "content": "My name is Asha."},
                                            {"role": "assistant", "content": "Nice to meet you, Asha."},
                                            {"role": "user", "content": "What is my name?"}]))

mock_llm.reset()
llm_client.reset_stats()
for i in range(30):
    llm_client.call_llm(hello)
print("30 calls: rate limited", llm_client.stats["rate_limited"], "requests sent", llm_client.stats["posts"])

last_reply = {"text": ""}


def to_dicts(prompt_messages):
    messages = []
    for message in prompt_messages:
        role = "user"
        if message.type == "system":
            role = "system"
        if message.type == "ai":
            role = "assistant"
        messages.append({"role": role, "content": message.content})
    return messages


def ask_model(prompt_value):
    reply = llm_client.call_llm(to_dicts(prompt_value.to_messages()))
    last_reply["text"] = reply
    return reply


labels = ["billing", "signal", "plan_change", "cancellation"]
tickets = pd.read_csv("data/raw/tickets.csv")
readable = tickets[tickets["text"] != "..."].copy()
true_labels = readable["true_category"].tolist()

examples = pd.read_csv("data/raw/few_shot_examples.csv")
example_texts = examples["text"].tolist()
example_labels = examples["label"].tolist()
example_lines = ""
for i in range(len(example_texts)):
    example_lines = example_lines + "Ticket: " + example_texts[i] + "\nLabel: " + example_labels[i] + "\n"

weak_prompt = "TICKET CLASSIFIER. Classify the ticket."
strong_prompt = ("TICKET CLASSIFIER. You work at the support desk of a TV and broadband company. "
                 "Read the ticket and pick its category. "
                 "Use one of these: billing, signal, plan_change, cancellation. "
                 "Reply with only the label. Do not make up new labels.")
few_prompt = strong_prompt + "\n\nHere are labelled examples:\n" + example_lines


def run_prompt(name, system_text):
    prompt = ChatPromptTemplate.from_messages([("system", system_text), ("human", "{ticket}")])
    chain = prompt | ask_model | StrOutputParser()
    mock_llm.reset()
    llm_client.reset_stats()
    replies = []
    for text in readable["text"].tolist():
        replies.append(chain.invoke({"ticket": text}))
    valid = 0
    correct = 0
    for i in range(len(replies)):
        if replies[i] in labels:
            valid += 1
        if replies[i] == true_labels[i]:
            correct += 1
    print(name, ": valid", valid, "correct", correct, "of", len(replies),
          "rate limits recovered", llm_client.stats["rate_limited"])
    return replies


print()
run_prompt("weak", weak_prompt)
zero_replies = run_prompt("zero-shot", strong_prompt)
few_replies = run_prompt("few-shot", few_prompt)

pd.DataFrame({"ticket_id": readable["ticket_id"].tolist(), "true_category": true_labels,
              "zero_shot": zero_replies, "few_shot": few_replies}).to_csv("outputs/ticket_classification.csv", index=False)

ticket_ids = readable["ticket_id"].tolist()
ticket_texts = readable["text"].tolist()
print("few-shot errors")
for i in range(len(few_replies)):
    if few_replies[i] != true_labels[i]:
        print("  ", ticket_ids[i], "true", true_labels[i], "predicted", few_replies[i], "|", ticket_texts[i])


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = Field(default=None, description="ID from the ticket, or null")
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"] = Field(
        description="billing, signal, plan_change, cancellation or other")
    urgency: int = Field(ge=1, le=5, description="1 is low, 5 is very urgent")
    wants_refund: bool = Field(description="True if they want money back")


record = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
print("\nurgency '3' became", record.urgency, type(record.urgency).__name__)
try:
    TicketRecord(subscriber_id="TP00001", category="billing", urgency=9, wants_refund=True)
except ValidationError as error:
    for problem in error.errors():
        print("urgency=9:", problem["loc"][0], problem["type"])
try:
    TicketRecord(subscriber_id="TP00001", category="refund", urgency=3, wants_refund=True)
except ValidationError as error:
    for problem in error.errors():
        print("category=refund:", problem["loc"][0], problem["type"])

parser = PydanticOutputParser(pydantic_object=TicketRecord)
system_text = ("TICKET EXTRACTOR. Read the support ticket and extract its fields. "
               "Reply with one JSON object only.\n{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", system_text), ("human", "{ticket}")])
prompt = prompt.partial(format_instructions=parser.get_format_instructions())
chain = prompt | ask_model | parser

mock_llm.reset()
llm_client.reset_stats()
results = []
failures = {"chatty prose": 0, "unreadable ticket": 0, "urgency out of range": 0, "category outside the list": 0}
all_ids = tickets["ticket_id"].tolist()
all_texts = tickets["text"].tolist()

for i in range(len(all_ids)):
    text = all_texts[i]
    attempts = 1
    record = None
    try:
        record = chain.invoke({"ticket": text})
    except OutputParserException as error:
        bad_reply = last_reply["text"]
        error_text = str(error)
        try:
            data = json.loads(bad_reply)
            if data["urgency"] == 7:
                failures["urgency out of range"] += 1
            else:
                failures["category outside the list"] += 1
        except json.JSONDecodeError:
            if bad_reply.startswith("I am unable"):
                failures["unreadable ticket"] += 1
            else:
                failures["chatty prose"] += 1

        messages = to_dicts(prompt.format_messages(ticket=text))
        retries = 0
        while record is None and retries < 2:
            messages.append({"role": "assistant", "content": bad_reply})
            messages.append({"role": "user", "content": "VALIDATION ERROR: " + error_text})
            reply = llm_client.call_llm(messages)
            retries += 1
            attempts += 1
            try:
                record = parser.invoke(reply)
            except OutputParserException as retry_error:
                bad_reply = reply
                error_text = str(retry_error)

    if record is None:
        status = "manual_review"
    elif attempts == 1:
        status = "valid"
    else:
        status = "valid_after_retry"
    results.append({"ticket_id": all_ids[i], "status": status, "attempts": attempts, "record": record})

lines = []
counts = {"valid": 0, "valid_after_retry": 0, "manual_review": 0}
refunds = 0
no_id = 0
for item in results:
    counts[item["status"]] += 1
    value = None
    if item["record"] is not None:
        value = json.loads(item["record"].model_dump_json())
        if item["record"].wants_refund:
            refunds += 1
        if item["record"].subscriber_id is None:
            no_id += 1
    lines.append(json.dumps({"ticket_id": item["ticket_id"], "status": item["status"],
                             "attempts": item["attempts"], "record": value}))
with open("outputs/ticket_extractions.jsonl", "w") as f:
    f.write("\n".join(lines) + "\n")
print("outcomes:", counts)
print("first-attempt failures:", failures)
print("rate limits recovered:", llm_client.stats["rate_limited"])
print("wants_refund true:", refunds, "| no subscriber_id:", no_id)

fallback = "I don't have enough information to answer that."
policy_files = ["cancellation_policy.txt", "plan_change_policy.txt", "recharge_and_refund_policy.txt",
                "retention_offers_policy.txt", "technical_support_policy.txt"]
policy_texts = {}
for name in policy_files:
    with open("data/policies/" + name) as f:
        policy_texts[name] = f.read()


def chunk_text(text, size=400, overlap=60):
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start = start + size - overlap
    return chunks


embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.Client()


def build_collection(collection_name, size, overlap):
    collection = client.create_collection(name=collection_name, embedding_function=embedder,
                                          metadata={"hnsw:space": "cosine"})
    documents = []
    ids = []
    metadatas = []
    for name in policy_files:
        chunks = chunk_text(policy_texts[name], size, overlap)
        for i in range(len(chunks)):
            documents.append(chunks[i])
            ids.append(name + "_" + str(i))
            metadatas.append({"source": name, "chunk": i})
    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    print("size", size, "overlap", overlap, "chunks:", len(documents))
    return collection


print()
for name in policy_files:
    print(name, "chunks:", len(chunk_text(policy_texts[name])))
large = build_collection("policies_400", 400, 60)
active = {"collection": large, "threshold": 0.0}


def retrieve(query, k=3):
    found = active["collection"].query(query_texts=[query], n_results=k)
    items = []
    for i in range(len(found["documents"][0])):
        items.append({"source": found["metadatas"][0][i]["source"],
                      "similarity": 1 - found["distances"][0][i],
                      "text": found["documents"][0][i]})
    return items


def answer(question):
    items = retrieve(question, 3)
    sources = []
    for item in items:
        sources.append(item["source"])
    if items[0]["similarity"] < active["threshold"]:
        return fallback, sources
    blocks = []
    for item in items:
        blocks.append("[" + item["source"] + "]\n" + item["text"])
    system = ("POLICY ASSISTANT. Answer the question using only the context below. "
              "If the context does not contain the answer, say that you do not have enough information.")
    user = "CONTEXT:\n" + "\n\n".join(blocks) + "\nQUESTION:\n" + question
    reply = llm_client.call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}])
    return reply, sources


def has_fact(text, fact):
    return fact in " ".join(text.split())


evaluation = pd.read_csv("data/raw/policy_eval.csv")
questions = evaluation["question"].tolist()
expected_files = evaluation["expected_file"].tolist()
facts = evaluation["expected_fact"].tolist()
no_answer = evaluation["expected_file"].isna().tolist()

top_sources = []
top_similarities = []
hits = []
for i in range(len(questions)):
    items = retrieve(questions[i], 3)
    top_sources.append(items[0]["source"])
    top_similarities.append(items[0]["similarity"])
    if no_answer[i]:
        hits.append("")
    else:
        hits.append(expected_files[i] in [items[0]["source"], items[1]["source"], items[2]["source"]])

top3 = 0
top1 = 0
yes_sims = []
no_sims = []
for i in range(len(questions)):
    if no_answer[i]:
        no_sims.append(top_similarities[i])
    else:
        yes_sims.append(top_similarities[i])
        if hits[i]:
            top3 += 1
        if top_sources[i] == expected_files[i]:
            top1 += 1
print("correct file in top 3:", top3, "| at rank 1:", top1, "of", len(yes_sims))

lowest = yes_sims[0]
highest = yes_sims[0]
total = 0
for value in yes_sims:
    total += value
    if value < lowest:
        lowest = value
    if value > highest:
        highest = value
highest_no = no_sims[0]
for value in no_sims:
    if value > highest_no:
        highest_no = value
    print("unanswerable similarity:", round(value, 3))
print("answerable similarity:", round(lowest, 3), "to", round(highest, 3), "mean", round(total / len(yes_sims), 3))

file_words = {}
for name in policy_files:
    file_words[name] = set(re.findall(r"[a-z]+", policy_texts[name].lower())) - mock_llm.STOP
keyword_hits = 0
for i in range(len(questions)):
    if not no_answer[i]:
        words = set(re.findall(r"[a-z]+", questions[i].lower())) - mock_llm.STOP
        best_file = policy_files[0]
        best_count = -1
        for name in policy_files:
            shared = len(words & file_words[name])
            if shared > best_count:
                best_count = shared
                best_file = name
        if best_file == expected_files[i]:
            keyword_hits += 1
print("keyword baseline correct:", keyword_hits)

active["threshold"] = (lowest + highest_no) / 2
print("threshold:", round(active["threshold"], 3), "| gap:", round(lowest - highest_no, 3))

mock_llm.reset()
llm_client.reset_stats()
grounded = []
for question in questions:
    reply, sources = answer(question)
    grounded.append(reply)
with_fact = 0
fallbacks = 0
for i in range(len(questions)):
    if no_answer[i]:
        if grounded[i] == fallback:
            fallbacks += 1
    elif has_fact(grounded[i], facts[i]):
        with_fact += 1
print("grounded answers with the fact:", with_fact, "| fallbacks:", fallbacks)

mock_llm.reset()
llm_client.reset_stats()
ungrounded = []
for question in questions:
    ungrounded.append(llm_client.call_llm([{"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                                           {"role": "user", "content": question}]))
print("ungrounded answer:", ungrounded[0])

expected_column = []
similarity_column = []
for i in range(len(questions)):
    if no_answer[i]:
        expected_column.append("")
    else:
        expected_column.append(expected_files[i])
    similarity_column.append(round(top_similarities[i], 4))
pd.DataFrame({"question": questions, "expected_file": expected_column, "top1_source": top_sources,
              "top1_similarity": similarity_column, "hit_at_3": hits, "grounded_answer": grounded,
              "ungrounded_answer": ungrounded}).to_csv("outputs/rag_eval.csv", index=False)

print()
small = build_collection("policies_200", 200, 30)


def count_facts_found(collection):
    active["collection"] = collection
    found = 0
    for i in range(len(questions)):
        if not no_answer[i]:
            items = retrieve(questions[i], 3)
            if has_fact(items[0]["text"] + " " + items[1]["text"] + " " + items[2]["text"], facts[i]):
                found += 1
    return found


def count_good_answers(collection):
    active["collection"] = collection
    mock_llm.reset()
    llm_client.reset_stats()
    found = 0
    for i in range(len(questions)):
        if not no_answer[i]:
            reply, sources = answer(questions[i])
            if has_fact(reply, facts[i]):
                found += 1
    return found


print("fact in top 3 chunks: size 400", count_facts_found(large), "| size 200", count_facts_found(small))
print("answers with the fact: size 400", count_good_answers(large), "| size 200", count_good_answers(small))
