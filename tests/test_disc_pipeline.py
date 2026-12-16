import csv,tempfile,unittest
from pathlib import Path
import numpy as np
from spinebench.disc_pipeline import instances,measurements,predict_instances,matched_scores,VERSION,FEATURES
from spinebench.lumbar_retraining import reviewed_anchors,lumbar_protocol,training_inputs
from spinebench.evaluate_disc_pipeline import validate_fold_manifest


class ConstantGrader:
    classes_=np.array([1,2,3,4,5])
    def predict_proba(self,x):return np.tile([.05,.1,.7,.1,.05],(len(x),1))


class PipelineTests(unittest.TestCase):
    def scan(self):
        image=np.zeros((9,80,100));mask=np.zeros(image.shape,np.int16)
        mask[2:7,20:50,20:25]=31
        mask[2:7,20:50,60:65]=13
        image[mask>0]=50;image[:,55:67,:]=100
        return image,mask,np.array([2.,1.,1.])

    def test_relative_order_does_not_inherit_wrong_anatomical_names(self):
        image,mask,spacing=self.scan()
        found=instances(mask,[13,31],spacing)
        self.assertTrue((found[mask==31]==1).all())
        self.assertTrue((found[mask==13]==2).all())
        _,rows=predict_instances(image,mask,spacing,[13,31],dict(model=ConstantGrader(),
                           feature_protocol=VERSION,features=list(FEATURES)))
        self.assertTrue(all(r['grade']==3 and r['anatomical_level'] is None for r in rows))

    def test_units_and_affine_signal_shift(self):
        image,mask,spacing=self.scan()
        a=measurements(image,mask==31,spacing)
        b=measurements(image*2-1000,mask==31,spacing)
        self.assertAlmostEqual(a['disc_volume_ml'],1.5)
        self.assertAlmostEqual(a['disc_height_mm'],5.)
        self.assertAlmostEqual(a['disc_to_csf_signal'],.5)
        self.assertAlmostEqual(a['disc_to_csf_signal'],b['disc_to_csf_signal'])

    def test_canal_mask_grader_cannot_silently_enter_image_only_pipeline(self):
        image,mask,spacing=self.scan()
        with self.assertRaisesRegex(ValueError,'protocol'):
            predict_instances(image,mask,spacing,[13,31],dict(model=ConstantGrader(),features=list(FEATURES),
                                                                   feature_protocol='expert-canal'))

    def test_reference_outside_fov_abstains(self):
        image,mask,spacing=self.scan()
        bad=np.roll(mask,50,axis=1)
        with self.assertRaises(ValueError):measurements(image,bad==31,spacing)

    def test_missing_and_ungradable_discs_reduce_accuracy(self):
        truth=np.zeros((10,10,40),int);pred=np.zeros_like(truth)
        truth[2:8,2:8,2:8]=201;truth[2:8,2:8,12:18]=202;truth[2:8,2:8,22:28]=203
        pred[truth==201]=1;pred[truth==202]=2;pred[2:8,2:8,32:38]=3
        report=matched_scores(truth,pred,{201:3,202:4,203:5},
             [dict(disc_instance=1,status='graded',grade=3),dict(disc_instance=2,status='ungradable'),
              dict(disc_instance=3,status='graded',grade=1)],np.ones(3))
        self.assertAlmostEqual(report['exact_grade_accuracy_all_reference_discs'],1/3)
        self.assertEqual(report['extra_predicted_instances'],1)
        self.assertEqual(np.array(report['confusion_5x6'])[:,-1].sum(),2)

    def manifest(self,folder,reviewed='true',status='usual_confirmed',reviewer='reviewer'):
        path=Path(folder)/'anchors.csv'
        path.write_text('source_id,lowest_vertebra,anatomy_status,reviewed,reviewer\nexample_t2,L5,'+
                        status+','+reviewed+','+reviewer+'\n')
        return path

    def test_no_unreviewed_or_transitional_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):reviewed_anchors(self.manifest(directory,status='transitional'))
            with self.assertRaises(ValueError):reviewed_anchors(self.manifest(directory,reviewer=''))

    def test_lumbar_label_supervision_and_folds(self):
        from spinebench import multidataset as md
        protocol=lumbar_protocol()
        self.assertEqual(protocol.sets[protocol.values[201]],frozenset({md.DISC['L5-S1']}))
        self.assertEqual(protocol.sets[protocol.values[1]],md.vertebra('L5'))
        cases=[md.Case('spider','example_t2','patient:example',Path('image'),Path('mask'),'spider'),
               md.Case('spider','other_t2','patient:other',Path('image'),Path('mask'),'spider')]
        with tempfile.TemporaryDirectory() as directory:
            updated,protocols=training_inputs(cases,self.manifest(directory))
            self.assertEqual(updated[0].protocol,protocol.name)
            self.assertEqual(updated[1].protocol,'spider')
            self.assertEqual(md.assign_folds(cases),md.assign_folds(updated))
            self.assertEqual(md.PROTOCOLS['spider'].values[201],'disc')

    def test_misassigned_segmentation_fold_is_rejected(self):
        from spinebench import multidataset as md
        cases=[md.Case('spider','example_t2','patient:example',Path('image'),Path('mask'),'spider')]
        correct=md.assign_folds(cases)[0]
        self.assertEqual(validate_fold_manifest(cases,[dict(dataset='spider',name='example_t2',fold=correct)]),
                         {'example_t2':correct})
        with self.assertRaisesRegex(ValueError,'fold'):
            validate_fold_manifest(cases,[dict(dataset='spider',name='example_t2',fold=(correct+1)%5)])

    def test_equivalent_voxel_order_is_accepted(self):
        import SimpleITK as sitk
        from spinebench.disc_pipeline import read_pair
        image,mask,_=self.scan()
        with tempfile.TemporaryDirectory() as directory:
            a=sitk.GetImageFromArray(image.transpose(2,1,0));b=sitk.GetImageFromArray(mask.transpose(2,1,0))
            b=sitk.DICOMOrient(b,'RAS')
            ip,mp=Path(directory)/'image.mha',Path(directory)/'prediction.nii.gz'
            sitk.WriteImage(a,str(ip));sitk.WriteImage(b,str(mp))
            actual,predicted,_,_=read_pair(ip,mp)
            np.testing.assert_array_equal(actual,image)
            np.testing.assert_array_equal(predicted,mask)


if __name__=='__main__':unittest.main()
