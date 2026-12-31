"""Offline correctness checks. Random tiny models do not test translation quality."""
import copy
import random
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from transformers import M2M100Config,M2M100ForConditionalGeneration
from maq.common import read_json,read_jsonl,write_csv,write_json
from maq.prepare import audit_and_families,draft,finalize,REVIEW_FIELDS
from maq.quant import (CalibratedLinear,pack_nibbles,unpack_nibbles,wrap_model,
                       save_packed,load_packed,quant_enabled,calibration_parameters)
from maq.scoring import contexts,encode,margins,score_logits,semantic_loss,teacher_summary
from maq.run import calibrate,generate,automatic_metrics
from maq.evaluate import blind,report

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


class TinyTokenizer:
    all_special_ids = [0,1,2,3,4,5]
    pad_token_id,unk_token_id = 1,3
    def __call__(self,text=None,text_target=None,padding=True,truncation=False,return_tensors=None):
        target = text_target is not None
        values = text_target if target else text
        if isinstance(values,str): values=[values]
        sequences = [[4 if target else 5]+[
            6+sum(word.encode("utf-8"))%24 for word in value.split()]+[2] for value in values]
        size = max(map(len,sequences))
        return {
            "input_ids":torch.tensor([s+[1]*(size-len(s)) for s in sequences]),
            "attention_mask":torch.tensor([[1]*len(s)+[0]*(size-len(s)) for s in sequences])
        }
    def convert_tokens_to_ids(self,lang): return 4
    def decode(self,ids,skip_special_tokens=True):
        return " ".join(f"tok{i}" for i in ids if i not in self.all_special_ids)


def tiny_model():
    config = M2M100Config(
        vocab_size=40,d_model=16,encoder_layers=1,decoder_layers=1,
        encoder_attention_heads=2,decoder_attention_heads=2,
        encoder_ffn_dim=32,decoder_ffn_dim=32,max_position_embeddings=64,
        pad_token_id=1,bos_token_id=0,eos_token_id=2,decoder_start_token_id=2,
        dropout=0,attention_dropout=0,activation_dropout=0)
    config._attn_implementation="eager"
    return M2M100ForConditionalGeneration(config).eval()


def tiny_config():
    config=read_json(ROOT/"configs/pilot.json")
    config.update({"steps":2,"top_k":8,"group_size":8,"max_new_tokens":8})
    return config


def fixture_cache(model,tokenizer,config):
    entries,ordinary=[],[]
    for group,x,xa in [
        ("polarity","Rina eats rice","Rina does not eat rice"),
        ("time","Rina eats rice","Rina ate rice")]:
        record={"group":group,"x":x,"x_alt":xa,"y":"Rina rice eats","y_alt":"Rina rice changed"}
        pairs=contexts(record)
        batch,mask=encode(tokenizer,pairs,config,"cpu")
        with torch.no_grad():
            summary=teacher_summary(model(**batch,use_cache=False).logits,batch["labels"],mask,8)
        # This synthetic flag exercises the calibration engine, not the research filter.
        entries.append({"record":record,"summary":summary,"teacher_ranks_both_correct":True})
        ordinary.append({"pairs":pairs,"summary":summary})
    return {"paired":entries,"ordinary":ordinary,"counts":{"polarity":1,"time":1},
            "teacher_seconds":0.0,"teacher_contexts":8}


CORPUS = ROOT/"data/raw/sentence_rules.csv"


class PilotTests(unittest.TestCase):
    def test_all_nibbles_round_trip_odd_length(self):
        values=torch.tensor(list(range(16))+[7],dtype=torch.uint8)
        self.assertTrue(torch.equal(unpack_nibbles(pack_nibbles(values),len(values)),values))

    def test_packed_linear_matches_fake_quant_and_has_no_original_weight(self):
        torch.manual_seed(4)
        module=CalibratedLinear(nn.Linear(11,7),8)
        x=torch.randn(3,11)
        packed=module.to_packed()
        self.assertTrue(torch.allclose(module(x),packed(x),atol=1e-6,rtol=1e-5))
        self.assertFalse(hasattr(packed,"weight"))
        self.assertEqual(packed.packed_weight.dtype,torch.uint8)

    def test_quantization_disabled_recovers_original_linear(self):
        original=nn.Linear(9,5)
        module=CalibratedLinear(original,8)
        module.enabled=False
        x=torch.randn(2,9)
        self.assertTrue(torch.equal(module(x),original(x)))

    def test_scale_gets_gradient_with_frozen_weights(self):
        module=CalibratedLinear(nn.Linear(11,7),8)
        module(torch.randn(3,11)).square().sum().backward()
        self.assertIsNone(module.weight.grad)
        self.assertGreater(float(module.theta.grad.abs().sum()),0)

    def test_contrast_alone_is_insufficient(self):
        # Positive total contrast can hide the first source's wrong ranking.
        scores=torch.tensor([0.,1.,0.,3.],requires_grad=True)
        teacher=torch.tensor([2.,0.,0.,2.])
        self.assertGreater(float(margins(scores).sum().detach()),0)
        self.assertGreater(float(semantic_loss(scores,teacher).detach()),0)

    def test_model_export_reload_and_generation(self):
        torch.manual_seed(3)
        model=tiny_model()
        wrap_model(model,8)
        x=torch.tensor([[5,10,11,2]])
        y=torch.tensor([[4,12,13,2]])
        with torch.no_grad(): before=model(input_ids=x,labels=y).logits
        with tempfile.TemporaryDirectory() as directory:
            manifest=save_packed(model,None,directory,{"test":True})
            loaded,_=load_packed(directory)
            with torch.no_grad(): after=loaded(input_ids=x,labels=y).logits
            self.assertTrue(torch.allclose(before,after,atol=1e-6,rtol=1e-5))
            self.assertTrue(manifest["aliases"])
            self.assertGreater(loaded.generate(input_ids=x,max_new_tokens=3).shape[1],1)

    def test_all_calibration_variants_and_export(self):
        config=tiny_config(); tokenizer=TinyTokenizer()
        for variant in ["o4","p4","s4","g4"]:
            with self.subTest(variant=variant):
                torch.manual_seed(8)
                model=tiny_model()
                cache=fixture_cache(model,tokenizer,config)
                wrap_model(model,8)
                before=[p.detach().clone() for p in calibration_parameters(model)]
                stats=calibrate(model,tokenizer,config,cache,variant,42,"cpu")
                self.assertEqual(stats["scoring_contexts"],32)
                self.assertTrue(any(not torch.equal(a,b) for a,b in zip(
                    before,calibration_parameters(model))))
                with tempfile.TemporaryDirectory() as directory:
                    save_packed(model,None,directory,{"test":True})
                    loaded,_=load_packed(directory)
                    items=[{"item_id":"test","family_id":"f","source":"Rina eats rice",
                            "reference":"Rina rice eats","groups":["polarity"]}]
                    predictions,perf=generate(loaded,tokenizer,items,config,"cpu")
                    self.assertEqual(len(predictions),1)
                    self.assertGreater(perf["resident_tensor_bytes"],0)
                    self.assertIn("chrf_plus_plus",automatic_metrics(predictions))

    @unittest.skipUnless(CORPUS.exists(),"needs the full corpus, which is not included")
    def test_real_dataset_audit(self):
        families,audit=audit_and_families(ROOT/"data/raw/sentence_rules.csv")
        self.assertEqual(audit["complete_rows"],4824)
        self.assertEqual(len(families),402)
        self.assertEqual(audit["skipped"],{"empty":416,"metadata_or_incomplete":2})

    def test_screening_flags_broken_polarity_rows(self):
        from maq.prepare import make_candidates
        labels=[f"{t}_{a}" for t in ["present","past","future"]
                for a in ["simple","continuous","perfect","perfect_continuous"]]
        family=[{"row_number":i,"label":label,"positive_en":"<name> eats rice.",
                 "positive_bn":"<name> ভাত খায়।","negative_en":"<name> does not eat rice.",
                 "negative_bn":"<name> ভাত খায় না।"} for i,label in enumerate(labels)]
        family[1]["negative_bn"]="<name> ভাত খায়।"
        family[2]["negative_bn"]="<name> does not eat rice."
        family[3]["negative_bn"]="<name> ভাত খায়নি।"
        flags={c["source_rows"]:c["flags"] for c in make_candidates(family,"f","train")
               if c["group"]=="polarity"}
        self.assertNotIn("alternative_lacks_negation",flags["0;0"])
        self.assertIn("alternative_lacks_negation",flags["1;1"])
        self.assertIn("non_bangla_target",flags["2;2"])
        self.assertNotIn("alternative_lacks_negation",flags["3;3"])

    @unittest.skipUnless(CORPUS.exists(),"needs the full corpus, which is not included")
    def test_review_gate_and_whole_family_splits(self):
        config=read_json(ROOT/"configs/pilot.json")
        config["target_contrasts"]={"train":2,"dev":2,"test":2}
        with tempfile.TemporaryDirectory() as directory:
            draft(ROOT/"data/raw/sentence_rules.csv",directory,config)
            with self.assertRaises(ValueError):
                finalize(Path(directory)/"review_queue.csv",directory,config)
            from maq.common import read_csv
            rows=read_csv(Path(directory)/"review_queue.csv")
            for i,row in enumerate(rows):
                row.update({"status":"keep","reviewer":"synthetic_test",
                            "x":f"Source unique {i}", "x_alt":f"Changed unique {i}",
                            "y":f"Target unique {i}","y_alt":f"Alternative unique {i}"})
            write_csv(Path(directory)/"review_queue.csv",rows,REVIEW_FIELDS)
            finalize(Path(directory)/"review_queue.csv",directory,config)
            sets=[{r["family_id"] for r in read_jsonl(Path(directory)/f"{s}.jsonl")}
                  for s in ["train","dev","test"]]
            self.assertTrue(all(not (sets[i]&sets[j]) for i in range(3) for j in range(i+1,3)))

    @unittest.skipUnless(CORPUS.exists(),"needs the full corpus, which is not included")
    def test_reviewed_event_family_merge_precedes_splitting(self):
        from maq.common import read_csv
        config=read_json(ROOT/"configs/pilot.json")
        config["target_contrasts"]={"train":2,"dev":2,"test":2}
        with tempfile.TemporaryDirectory() as directory:
            draft(ROOT/"data/raw/sentence_rules.csv",directory,config)
            rows=read_csv(Path(directory)/"family_map.csv")
            for row in rows[:2]:row["event_family_id"]="merged_event"
            map_path=Path(directory)/"reviewed_family_map.csv"
            write_csv(map_path,rows,list(rows[0]))
            draft(ROOT/"data/raw/sentence_rules.csv",directory,config,map_path)
            candidates=read_csv(Path(directory)/"all_candidates.csv")
            merged=[r for r in candidates if r["family_id"]=="merged_event"]
            self.assertEqual(len(merged),30)
            self.assertEqual(len({r["split"] for r in merged}),1)

    @unittest.skipUnless(CORPUS.exists(),"needs the full corpus, which is not included")
    def test_training_review_edits_do_not_resample_test_items(self):
        from maq.common import read_csv
        config=read_json(ROOT/"configs/pilot.json")
        config["target_contrasts"]={"train":2,"dev":2,"test":2}
        with tempfile.TemporaryDirectory() as directory:
            draft(ROOT/"data/raw/sentence_rules.csv",directory,config)
            review=Path(directory)/"review_queue.csv"
            rows=read_csv(review)
            for i,row in enumerate(rows):
                row.update({"status":"keep","reviewer":"synthetic_test",
                            "x":f"Unique source {i}","x_alt":f"Unique changed {i}",
                            "y":f"Unique target {i}","y_alt":f"Unique alternative {i}"})
            write_csv(review,rows,REVIEW_FIELDS)
            finalize(review,directory,config)
            before={s:read_jsonl(Path(directory)/f"{s}.jsonl") for s in ["dev","test"]}
            selected={r["contrast_id"] for r in read_jsonl(Path(directory)/"train.jsonl")}
            unused=next(r for r in rows if r["split"]=="train" and r["contrast_id"] not in selected)
            unused["status"]="drop"
            write_csv(review,rows,REVIEW_FIELDS)
            finalize(review,directory,config)
            for split in ["dev","test"]:
                self.assertEqual(before[split],read_jsonl(Path(directory)/f"{split}.jsonl"))

    def test_blinded_export_rejects_precision_mismatch(self):
        from maq.common import write_jsonl
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for variant,dtype in [("fp","torch.float32"),("r4","torch.float16")]:
                write_json(root/variant/"summary.json",{"variant":variant,"seed":42,
                    "resolved_revision":"same","split":"test","config":{},
                    "dtype":dtype,"device":"cpu","gpu":None})
                write_jsonl(root/variant/"predictions.jsonl",[{
                    "item_id":"a","family_id":"f","source":"source","reference":"reference",
                    "translation":"translation","groups":["polarity"]}])
            with self.assertRaisesRegex(ValueError,"dtype"):
                blind([root/"fp",root/"r4"],root/"blind")

    def test_blind_evaluation_and_fp_correct_denominator(self):
        from maq.common import write_jsonl,read_csv
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); dirs=[]
            for variant in ["fp","r4","p4","g4"]:
                folder=root/variant; dirs.append(folder)
                write_json(folder/"summary.json",{"variant":variant,"seed":42,
                    "resolved_revision":"same","split":"test","config":{},
                    "dtype":"torch.float32","device":"cpu","gpu":None})
                write_jsonl(folder/"predictions.jsonl",[
                    {"item_id":str(i),"family_id":f"family{i}","source":f"source{i}",
                     "reference":f"ref{i}","translation":f"{variant}_translation{i}",
                     "groups":["polarity"]} for i in range(4)])
            blind(dirs,root/"blind")
            rows=read_csv(root/"blind/human_blind.csv")
            for row in rows:
                row.update({k:"0" for k in ["polarity_error","temporal_error",
                                           "other_meaning_error","unjudgeable"]})
                row["reviewer"]="synthetic_test"
                if row["translation"]=="fp_translation0":row["other_meaning_error"]="1"
                if row["translation"]=="r4_translation1":row["polarity_error"]="1"
            write_csv(root/"blind/human_blind.csv",rows,list(rows[0]))
            report(root/"blind/human_blind.csv",root/"blind/private_key.json",
                   root/"report","fp_seed42",[("g4_seed42","p4_seed42")])
            result=read_json(root/"report/human_report.json")
            self.assertEqual(result["metrics"]["r4_seed42"]["fp_correct_items"],3)
            self.assertEqual(result["metrics"]["r4_seed42"]["compression_induced_semantic_errors"],1)


if __name__=="__main__":
    unittest.main()
