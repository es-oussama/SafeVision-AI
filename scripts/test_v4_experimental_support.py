"""Meaningful offline checks on synthetic fixtures; never train or load weights."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile
from PIL import Image
import v4_experiment_support as v4

BASE=Path(__file__).resolve().parents[1]
QA=BASE/'datasets/v4_experimental_20261215/qa'

class ExperimentTests(unittest.TestCase):
    def setUp(self):
        QA.mkdir(parents=True,exist_ok=True)
        self.tmp=Path(tempfile.mkdtemp(prefix='fixture-',dir=QA)).resolve()
        self.assertIn(QA.resolve(),self.tmp.parents)
    def tearDown(self):
        # Only the newly created fixture path, resolved inside the explicit QA root.
        if QA.resolve() not in self.tmp.resolve().parents:raise RuntimeError('Unsafe cleanup')
        shutil.rmtree(self.tmp)
    def bind(self,root):
        v4.dump(root/'FILES_SHA256.json',{'files':{p.relative_to(root).as_posix():v4.sha(p)
            for p in root.rglob('*') if p.is_file() and p.name!='FILES_SHA256.json'}})
    def fixture(self):
        root=self.tmp/'dataset';images=[]
        for split,color in [('train',(20,50,100)),('val',(120,50,10))]:
            ip=root/f'images/{split}/{split}.jpg';ip.parent.mkdir(parents=True);Image.new('RGB',(8,6),color).save(ip)
            lp=root/f'labels/{split}/{split}.txt';lp.parent.mkdir(parents=True);lp.write_text('1 0.5 0.5 1 1\n')
            with Image.open(ip) as im:rgb=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
            images.append({'split':split,'image':ip.relative_to(root).as_posix(),'label':lp.relative_to(root).as_posix(),
                'image_sha256':v4.sha(ip),'label_sha256':v4.sha(lp),'rgb_sha256':rgb,'width':8,'height':6,
                'source_group':'fixture-'+split,'human_verified':False})
        (root/'data.yaml').write_text(v4.DATA_YAML,encoding='utf-8')
        v4.dump(root/'EXPERIMENTAL_MANIFEST.json',{'mode':v4.MODE,'class_names':v4.CLASSES,'annotations_status':'provisional',
            'strict_training_ready':False,'images':images,'partition_images':{'train':1,'val':1}})
        v4.dump(root/'metadata/reserved-exclusions.json',{'test_byte_sha256':[],'test_rgb_sha256':[],
            'diagnostic_byte_sha256':[],'diagnostic_rgb_sha256':[],'test_source_groups':[]})
        self.bind(root);return root
    def test_matching_duplicate_and_wrong_class(self):
        measured=v4.match_counts([(0,[0,0,10,10]),(0,[0,0,10,10]),(2,[20,20,30,30])],
            [(0,[0,0,10,10]),(1,[20,20,30,30])])
        self.assertEqual(measured['0'],{'TP':1,'FP':1,'FN':0})
        self.assertEqual(measured['1'],{'TP':0,'FP':0,'FN':1})
        self.assertEqual(measured['2'],{'TP':0,'FP':1,'FN':0})
    def test_matching_augmenting_path_not_greedy_undercount(self):
        result=v4.match_counts([(1,[0,0,18,10]),(1,[0,0,9,10])],[(1,[0,0,10,10]),(1,[8,0,18,10])])
        self.assertEqual(result['1'],{'TP':2,'FP':0,'FN':0})
    def test_metrics_undefined_denominators_and_micro_counts(self):
        self.assertEqual(v4.score_counts({'TP':2,'FP':1,'FN':1})['F1'],2/3)
        self.assertIsNone(v4.score_counts({'TP':0,'FP':0,'FN':0})['Precision'])
    def test_drive_changed_files_copied_and_failed_copies_abort(self):
        local=self.tmp/'local';remote=self.tmp/'drive';local.mkdir();p=local/'checkpoint.fixture';p.write_bytes(b'first synthetic fixture')
        backup=v4.DriveBackup(local,remote);backup.sync('fixture',3)
        self.assertEqual(p.read_bytes(),(remote/p.name).read_bytes())
        p.write_bytes(b'second synthetic fixture bytes');backup.sync('fixture-final')
        self.assertEqual(v4.sha(p),v4.sha(remote/p.name))
        self.assertEqual(v4.read(remote/'BACKUP_RECEIPT.json')['epoch_zero_based'],3)
        p.write_bytes(b'third synthetic fixture')
        with mock.patch.object(v4.shutil,'copyfile',side_effect=OSError('simulated Drive quota')):
            with self.assertRaisesRegex(RuntimeError,'backup failed'):backup.sync('fixture-failure')
        self.assertNotEqual(v4.sha(p),v4.sha(remote/p.name))
    def test_traversal_zip_rejected_before_any_extraction(self):
        archive=self.tmp/'hostile-fixture.zip';payload=b'not a dataset'
        content={'files':{'../outside.fixture':hashlib.sha256(payload).hexdigest()}}
        raw=json.dumps(content).encode()
        with zipfile.ZipFile(archive,'w') as z:z.writestr('../outside.fixture',payload);z.writestr('FILES_SHA256.json',raw)
        destination=self.tmp/'new-output'
        with self.assertRaisesRegex(ValueError,'Unsafe relative path'):
            v4.extract_verified(archive,destination,v4.sha(archive),hashlib.sha256(raw).hexdigest())
        self.assertFalse(destination.exists());self.assertFalse((self.tmp/'outside.fixture').exists())
    def test_epoch_callback_records_actual_batch_and_learning_rates(self):
        local=self.tmp/'local';remote=self.tmp/'drive';local.mkdir()
        trainer=SimpleNamespace(save_dir=local,epoch=2,batch_size=8,args=SimpleNamespace(batch=16),
            train_loader=SimpleNamespace(batch_size=8),accumulate=8,
            optimizer=SimpleNamespace(param_groups=[{'lr':.001},{'lr':.0005}]))
        backup=v4.DriveBackup(local,remote);backup.on_epoch_end(trainer)
        actual=v4.read(remote/'experiment-metadata/effective-epoch-settings.json')
        self.assertEqual(actual['effective_batch_size'],8)
        self.assertEqual(actual['argument_batch'],16)
        self.assertEqual(actual['group_learning_rates'],[.001,.0005])
    def test_integrity_rejects_tampered_label(self):
        root=self.fixture();self.assertTrue(v4.audit(root)['experimental_data_usable'])
        (root/'labels/val/val.txt').write_text('1 0.5 0.5 0.5 0.5\n')
        with self.assertRaisesRegex(ValueError,'Changed/symlinked'):v4.audit(root)
    def test_same_source_cannot_cross_train_val(self):
        root=self.fixture();receipt=v4.read(root/'EXPERIMENTAL_MANIFEST.json')
        for row in receipt['images']:row['source_group']='same-fixture-capture'
        v4.dump(root/'EXPERIMENTAL_MANIFEST.json',receipt);self.bind(root)
        with self.assertRaisesRegex(ValueError,'source collection crosses'):v4.audit(root)
    def test_reserved_test_fingerprint_is_a_hard_rejection(self):
        root=self.fixture();receipt=v4.read(root/'EXPERIMENTAL_MANIFEST.json');reserved=v4.read(root/'metadata/reserved-exclusions.json')
        reserved['test_byte_sha256']=[receipt['images'][0]['image_sha256']]
        v4.dump(root/'metadata/reserved-exclusions.json',reserved);self.bind(root)
        with self.assertRaisesRegex(ValueError,'reserved image'):v4.audit(root)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ExperimentTests))
    v4.dump(QA/'support-tests.json',{'passed':result.wasSuccessful(),'tests':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'fixtures_only':True,
        'model_inference_performed':False,'training_performed':False,'human_signatures_generated':0})
    raise SystemExit(0 if result.wasSuccessful() else 1)
