"""Focused correctness checks; synthetic fixtures are never experimental results."""
from __future__ import annotations
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import torch
import numpy as np
import data
from common import exact_id_join, read_jsonl, write_jsonl, write_json, read_json
from evaluation import normalized_log_likelihood, preference, edit_ratio, edit_bin
from analysis import bootstrap, source_group, summarize_stress
from method import seed_all, backward_mle


def tiny_model():
    from transformers import T5Config, T5ForConditionalGeneration
    return T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=16, d_ff=32,
        num_layers=1, num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))


def test_exact_manifest_and_disjoint_splits():
    manifest, splits, _ = data.build()
    assert manifest['counts'] == {'train':159, 'dev':20, 'stress':20, 'stress_pairs':60, 'test':819}
    assert manifest['excluded'][0]['augmented_row'] == 38
    assert manifest['excluded'][0]['test_id'] == '13809894'
    sets = [set(manifest['splits'][n]) for n in ('train','dev','stress')]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(list(data.contrast_pairs(splits['stress']))) == 60


def test_normalization_and_hash():
    assert data.normalize('  A\r\n B  ') == 'A\n B'
    assert data.stable_id(' A\r\nB ') == data.stable_id('A\nB')
    assert data.stable_id('A  B') != data.stable_id('A B')


def test_human_only_target_view():
    view = data.mle_view([{'id':'x', 'dialogue':'D', 'reference_summary':'HUMAN',
                           'summaries':[{'pos':'TEACHER', 'neg':'ERROR'}]}])
    assert view == [{'id':'x', 'dialogue':'D', 'target':'HUMAN', 'target_source':'human'}]


def test_padding_independent_likelihood():
    logits = torch.zeros(2, 4, 8)
    labels = torch.tensor([[2,1,-100,-100], [3,4,5,1]])
    scores = normalized_log_likelihood(logits, labels)
    assert torch.allclose(scores, torch.tensor([-math.log(8), -math.log(8)]))
    logits[0,2:,0] = 100
    assert torch.allclose(normalized_log_likelihood(logits, labels), scores)
    with pytest.raises(ValueError):
        normalized_log_likelihood(logits[:1], torch.full((1,4),-100))


@pytest.mark.parametrize('gap,want',[(1e-8, .5),(-1e-8,.5),(1.01e-8,1),(-1.01e-8,0),(0,.5)])
def test_tie_boundaries(gap,want):
    assert preference(gap) == want


@pytest.mark.parametrize('ratio,want',[(0,'low'),(.15,'low'),(.1501,'medium'),(.30,'medium'),(.3001,'high')])
def test_edit_bins(ratio,want):
    assert edit_bin(ratio)==want


def test_word_distance_and_length_groups():
    assert edit_ratio('a b c','a z c') == pytest.approx(1/3)
    assert edit_ratio('','') == 0
    assert edit_ratio('A','a') == 1
    assert [source_group(n) for n in (256,257,512,513)] == ['<=256','257-512','257-512','>512']


def test_join_reorders_and_rejects_bad_ids():
    expected=[{'id':'a'},{'id':'b'}]
    assert exact_id_join([{'id':'b'},{'id':'a'}], expected)==expected
    with pytest.raises(ValueError):
        exact_id_join([{'id':'a'},{'id':'a'}],expected)


def fixture_clusters():
    return [{'dialogue_id':i, 'pair_index':j, 'gap':float(i), 'preference':float(i),
             'edit_bin':'low'} for i in range(2) for j in range(3)]


def test_cluster_bootstrap_and_pairing():
    rows=fixture_clusters()
    result=bootstrap(rows)
    assert result==bootstrap(rows)
    assert result['gap']['mean']==.5
    assert bootstrap(rows, other=rows)['gap']['ci95']==[0.,0.]
    summary=summarize_stress(rows)
    assert summary['n_dialogues']==2 and summary['n_pairs']==6
    assert summary['edit_bins']['high']['count']==0
    assert summary['edit_bins']['high']['mean_gap'] is None
    with pytest.raises(ValueError):
        bootstrap(rows[:-1])


def test_seed_before_construction():
    seed_all(42)
    a=tiny_model().shared.weight.detach().clone()
    seed_all(42)
    b=tiny_model().shared.weight.detach().clone()
    assert torch.equal(a,b)


def test_gradients_token_weighting_and_reload(tmp_path):
    seed_all(42)
    model=tiny_model()
    model.eval()  # dropout disabled, makes weighted-loss calculation exact.
    rows=[{'id':'a','input_ids':torch.tensor([[2,3,1]]),'attention_mask':torch.ones(1,3,dtype=torch.long),
           'labels':torch.tensor([[4,1]])},
          {'id':'b','input_ids':torch.tensor([[3,2,1]]),'attention_mask':torch.ones(1,3,dtype=torch.long),
           'labels':torch.tensor([[5,6,1,-100]])}]
    with torch.no_grad():
        expected=sum(float(model(**{k:v for k,v in r.items() if k!='id'}).loss)*int(r['labels'].ne(-100).sum()) for r in rows)/5
    actual,count=backward_mle(model,rows,'cpu')
    assert count==5 and actual==pytest.approx(expected,abs=1e-6)
    assert model.shared.weight.grad is not None
    assert torch.isfinite(model.shared.weight.grad).all()
    model.save_pretrained(tmp_path,safe_serialization=True)
    restored=type(model).from_pretrained(tmp_path)
    restored.eval()
    with torch.no_grad():
        inputs={k:v for k,v in rows[0].items() if k!='id'}
        assert torch.allclose(model(**inputs).logits,restored(**inputs).logits)
        output=restored.generate(input_ids=rows[0]['input_ids'],num_beams=4,max_new_tokens=5)
        assert output.shape[0]==1 and output.shape[1]<=6


def test_atomic_json_and_nonfinite_rejection(tmp_path):
    path=tmp_path/'rows.jsonl'
    write_jsonl(path,[{'id':'a','value':1}])
    assert read_jsonl(path)==[{'id':'a','value':1}]
    with pytest.raises(ValueError):
        write_json(tmp_path/'bad.json',{'value':float('nan')})


def test_rouge_worker_actual_adapter(tmp_path):
    from evaluation import metric_worker
    result=metric_worker('rouge',[{'id':'fixture','dialogue':'A synthetic unit-test source.',
                                  'reference':'one two three','prediction':'one two three'}])
    assert result['scores'][0]['rougeL']==1
    assert not (Path(__file__).parent/'runs'/'fixture').exists()
