"""Testa os carregadores e a extração de prompts contra um repositório oficial simulado."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memo_exp import official  # noqa: E402


def fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "MeMo"
    ds = repo / "data_synthesis_pipeline"
    (ds / "data_subsets").mkdir(parents=True)
    (ds / "nqa_subset_utils.py").write_text('SUBSET_10_DOC_IDS=["d1"]\nSUBSET_5_1_DOC_IDS=[]\nSUBSET_5_2_DOC_IDS=[]\n')
    (ds / "bcp_data_utils.py").write_text("import json\nBROWSECOMP_QUERY_IDS_TO_SKIP = ['3']\nopen('nao_existe.json')\n")
    (ds / "data_subsets" / "bcp_300_queries_id.json").write_text(json.dumps(["1", "3"]))
    un = repo / "evaluation_pipeline" / "unstructured_multi_turn_baseline"
    un.mkdir(parents=True)
    (un / "eval_msq_trng_naive_multi_step.py").write_text(
        "from musique_data_utils import x  # quebraria se executado\n"
        "def generate_naive_loop_prompt(question, conversation_history):\n"
        "    return f'LOOP {question} {len(conversation_history)}'\n")
    return repo


def write(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_loaders_match_official_field_mapping(tmp_path):
    repo = fake_repo(tmp_path)
    msq = tmp_path / "msq.jsonl"
    write(msq, [{"query_id": "2hop__1", "question": "q?", "answers": ["a"], "hop": "2hop"}])
    assert official.load_questions(repo, "msq", msq) == [
        {"question_no": "2hop__1", "question": "q?", "groundtruth": ["a"], "hop": "2hop"}]

    nqa = tmp_path / "nqa.jsonl"
    write(nqa, [{"query_id": "n1", "question": "q1", "answers": ["x"], "document_id": "d1"},
                {"query_id": "n2", "question": "q2", "answers": ["y"], "document_id": "d2"}])
    rows = official.load_questions(repo, "nqa", nqa, 10)
    assert [r["question_no"] for r in rows] == ["n1"]

    bcp = tmp_path / "bcp.jsonl"
    write(bcp, [{"query_id": "1", "query": "b1", "answer": "A"}, {"query_id": "2", "query": "b2", "answer": "B"},
                {"query_id": "3", "query": "b3", "answer": "C"}])
    rows = official.load_questions(repo, "bcp", bcp, 300)
    assert rows == [{"question_no": "1", "question": "b1", "groundtruth": "A"}]


def test_naive_loop_extracted_without_running_script(tmp_path):
    repo = fake_repo(tmp_path)
    fn = official._load_function(
        repo / "evaluation_pipeline/unstructured_multi_turn_baseline/eval_msq_trng_naive_multi_step.py",
        "generate_naive_loop_prompt")
    assert fn("q", [1, 2]) == "LOOP q 2"
