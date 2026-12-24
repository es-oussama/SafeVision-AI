"""Synthetic provisional-reference tests. No weights/model/inference are used."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts import evaluate_human_annotations as core
from scripts import evaluate_preliminary_annotations as preliminary
from tests import test_human_annotation_evaluation as fixtures


class PreliminaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.AnnotationGateTests.setUpClass()
        cls.pack=fixtures.AnnotationGateTests.pack
        cls.document=deepcopy(fixtures.AnnotationGateTests.document)
        for item in cls.document['items']:
            item['annotation_status']='draft'
            for key in ('annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed'):
                item[key]=None

    @classmethod
    def tearDownClass(cls):fixtures.AnnotationGateTests.tearDownClass()

    def test_preliminary_accepts_drafts_without_mutating_or_signing_and_strict_still_refuses(self):
        doc=deepcopy(self.document)
        checked=core.validate_annotations(doc,self.pack,reference_mode='preliminary')
        self.assertEqual(doc,self.document)
        self.assertEqual(len(checked),30)
        self.assertTrue(all(i['annotation_status']=='draft' and i['reviewer'] is None and i['annotated_at'] is None for i in checked))
        with self.assertRaises(core.AnnotationValidationError):core.validate_annotations(doc,self.pack)
        with self.assertRaises(core.AnnotationValidationError):core.validate_annotations(doc,self.pack,reference_mode='unexpected')

    def test_preliminary_does_not_relax_classes_geometry_provenance_or_ownership(self):
        mutations=[lambda d:d.update(classes={'0':'Person'}),
            lambda d:d['items'][0].update(frame_index=999),
            lambda d:d['items'][0]['objects'][0].update(bbox=[0,0,25,10]),
            lambda d:d['items'][0]['objects'][0].update(bbox=[0,0,float('nan'),10]),
            lambda d:d['items'][0]['objects'][0].update(class_id=3),
            lambda d:d['items'][0].update(person_equipment_relations=[{'person_id':'missing','equipment_id':'H1'}])]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                doc=deepcopy(self.document);mutate(doc)
                with self.assertRaises(core.AnnotationValidationError):core.validate_annotations(doc,self.pack,reference_mode='preliminary')

    def test_unannotated_or_unknown_empty_reference_is_not_a_provisional_negative(self):
        doc=deepcopy(self.document);doc['items'][0].update(annotation_status='unannotated',objects=[])
        with self.assertRaises(core.AnnotationValidationError):core.validate_annotations(doc,self.pack,reference_mode='preliminary')
        doc['items'][0]['annotation_status']='draft'
        with self.assertRaises(core.AnnotationValidationError):core.validate_annotations(doc,self.pack,reference_mode='preliminary')
        doc['items'][0]['confirmed_empty']=True
        self.assertEqual(core.validate_annotations(doc,self.pack,reference_mode='preliminary')[0]['objects'],[])

    def archive(self):
        fixture=fixtures.AnnotationGateTests(methodName='test_exact_archive_matches_and_changed_source_model_params_shape_are_refused')
        archive,_,models=fixture.make_archive()
        archive['items']=[r for r in archive['items'] if r['confidence']==.25]
        archive['parameters']=core.prediction_parameters(preliminary.CONFIDENCES)
        archive['pack_manifest_sha256']=core.sha256(self.pack/'manifest.json')
        items=core.validate_annotations(deepcopy(self.document),self.pack,reference_mode='preliminary')
        return archive,items,models

    def test_only_requested_confidence_has90_cases_and_strict_archive_contract_stays180(self):
        archive,items,models=self.archive()
        args=(archive,items,core.sha256(self.pack/'manifest.json'),models,'native',{'test':'code-sha'})
        rows=core.validate_predictions(*args,confidences=(.25,))
        self.assertEqual(len(rows),90)
        with self.assertRaises(core.AnnotationValidationError):core.validate_predictions(*args)
        self.assertEqual(core.CONFIDENCES,(.15,.25))
        self.assertEqual(preliminary.CONFIDENCES,(.25,))

    def test_global_micro_is_pooled_counts_and_macro_is_separate(self):
        base={'mode':'test','checkpoint':'synthetic','input_size':640,'confidence':.25}
        rows=[{**base,**core.metric_counts(8,2,2)}, {**base,**core.metric_counts(1,3,0)}, {**base,**core.metric_counts(0,0,5)}]
        g=preliminary.aggregate_metrics(rows)[0]
        self.assertEqual((g['tp'],g['fp'],g['fn']),(9,5,7))
        self.assertEqual(g['precision'],9/14)
        self.assertEqual(g['recall'],9/16)
        self.assertEqual(g['f1'],18/30)
        self.assertAlmostEqual(g['macro_f1'],(.8+.4+0)/3)

    def test_validate_only_never_loads_models_or_creates_output(self):
        p=self.pack/'synthetic-provisional-validate.json';p.write_text(json.dumps(self.document),encoding='utf-8')
        args=SimpleNamespace(preliminary=True,annotations=p,pack=self.pack,validate_only=True)
        with (patch.object(core,'expected_models',side_effect=AssertionError('No model operation')),
                patch.object(core,'infer_after_gt_gate',side_effect=AssertionError('No inference')),
                redirect_stdout(io.StringIO())):
            self.assertEqual(preliminary.run(args),0)

    def test_synthetic_archive_end_to_end_labels_every_metric_preliminary_and_keeps_input_bytes(self):
        archive,items,models=self.archive()
        annotation=self.pack/'synthetic-provisional.json';annotation.write_text(json.dumps(self.document),encoding='utf-8')
        pred=self.pack/'synthetic-025-predictions.json';pred.write_text(json.dumps(archive),encoding='utf-8')
        output=self.pack/'SYNTHETIC_NOT_REAL_preliminary_results'
        args=SimpleNamespace(preliminary=True,annotations=annotation,pack=self.pack,validate_only=False,
            infer=False,predictions=pred,output=output)
        before=annotation.read_bytes()
        with patch.object(core,'expected_models',return_value=models),patch.object(core,'prediction_code_sha',return_value={'test':'code-sha'}),redirect_stdout(io.StringIO()):
            self.assertEqual(preliminary.run(args),0)
        summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['evaluation_status'],preliminary.STATUS)
        self.assertEqual(summary['signed_verified_images'],0)
        self.assertEqual(summary['prediction_cases'],90)
        self.assertEqual(len(summary['class_metrics']),9)
        self.assertTrue(all(r['tp']==30 and r['fn']==0 for r in summary['global_metrics']))
        self.assertEqual(annotation.read_bytes(),before)
        self.assertEqual((output/'reference-provisional-snapshot.json').read_bytes(),before)
        self.assertTrue(all(i['reviewer'] is None and i['annotation_status']=='draft' for i in json.loads(before)['items']))


if __name__=='__main__':unittest.main()
