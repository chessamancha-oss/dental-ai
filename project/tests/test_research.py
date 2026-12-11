import unittest,json,sys,io,contextlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'dependencies'))
import numpy as np,pandas as pd,yaml
from metrics import *
from predictor import unflip,suppress,fuse,predict_image
from unittest.mock import patch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def p(box=(0,0,10,10),score=.9):return {'xyxy':list(box),'score':score}
def coco_metrics(pred,ref):
    ids={k:i+1 for i,k in enumerate(sorted(ref))};ann=[];dt=[]
    for k,boxes in ref.items():
        for b in boxes:
            x,y,x2,y2=b;ann.append(dict(id=len(ann)+1,image_id=ids[k],category_id=1,bbox=[x,y,x2-x,y2-y],area=(x2-x)*(y2-y),iscrowd=0))
    for k,boxes in pred.items():
        for b in sorted(boxes,key=lambda b:-b['score'])[:100]:
            x,y,x2,y2=b['xyxy'];dt.append(dict(image_id=ids[k],category_id=1,bbox=[x,y,x2-x,y2-y],score=b['score']))
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset={'images':[dict(id=i,file_name=k) for k,i in ids.items()],'categories':[dict(id=1,name='caries')],'annotations':ann,'info':{}}
        gt.createIndex();det=gt.loadRes(dt);ev=COCOeval(gt,det,'bbox');ev.evaluate();ev.accumulate();ev.summarize()
    return {'mAP50_95_101point':float(ev.stats[0]),'AP50_101point':float(ev.stats[1])}

class Geometry(unittest.TestCase):
    def test_iou_identity(self):np.testing.assert_allclose(ious([[0,0,4,4]],[[0,0,4,4]]),[[1]])
    def test_iou_disjoint(self):self.assertEqual(ious([[0,0,4,4]],[[5,5,8,8]])[0,0],0)
    def test_iou_partial(self):self.assertAlmostEqual(ious([[0,0,2,2]],[[1,0,3,2]])[0,0],1/3)
    def test_iou_empty(self):self.assertEqual(ious([],[[0,0,1,1]]).shape,(0,1))
    def test_iou_degenerate(self):self.assertEqual(ious([[0,0,0,0]],[[0,0,0,0]])[0,0],0)
    def test_iou_symmetry(self):
        a=[[0,0,3,4],[2,4,8,9]];b=[[1,2,5,6]];np.testing.assert_allclose(ious(a,b),ious(b,a).T)
    def test_ios_nested(self):self.assertEqual(ious([[1,1,2,2]],[[0,0,3,3]],mode='ios')[0,0],1)
    def test_flip_roundtrip(self):self.assertEqual(unflip(unflip([3,4,8,9],20),20),[3,4,8,9])
    def test_flip_location(self):self.assertEqual(unflip([3,4,8,9],20),[12,4,17,9])
    def test_nms_duplicate(self):self.assertEqual(len(suppress([p(),p(score=.8)])),1)
    def test_nms_far(self):self.assertEqual(len(suppress([p(),p([30,30,40,40])])),2)
    def test_nested_filter(self):self.assertEqual(len(suppress([p(),p([1,1,2,2],.8)],nested=.8)),1)
    def test_nms_empty(self):self.assertEqual(suppress([]),[])
    def test_fusion_identical(self):self.assertAlmostEqual(fuse([[p()],[p()]])[0]['score'],.9)
    def test_fusion_unmatched_penalty(self):self.assertAlmostEqual(fuse([[p()],[]])[0]['score'],.45)
    def test_fusion_no_same_source_merge(self):self.assertEqual(len(fuse([[p(),p()],[]])),2)
    def test_fusion_empty(self):self.assertEqual(fuse([[],[]]),[])
    def test_tile_offsets(self):
        with patch('predictor.infer',side_effect=lambda *a:[p([1,2,4,5])]):
            boxes=predict_image(None,np.zeros((10,20,3),np.uint8),{'size':768,'mode':'tiles'})
        self.assertEqual([b['xyxy'] for b in boxes],[[1,2,4,5],[9,2,12,5]])
    def test_flip_maps_to_original(self):
        with patch('predictor.infer',side_effect=[[p([1,2,4,5])],[p([16,2,19,5])]]):
            boxes=predict_image(None,np.zeros((10,20,3),np.uint8),{'size':768,'mode':'flip'})
        np.testing.assert_allclose(boxes[0]['xyxy'],[1,2,4,5]);self.assertEqual(len(boxes),1)

class Metrics(unittest.TestCase):
    def test_perfect_classification(self):self.assertEqual(classification([0,1],[.1,.9],.5)['balanced_accuracy'],1)
    def test_all_wrong(self):self.assertEqual(classification([0,1],[.9,.1],.5)['accuracy'],0)
    def test_empty_positive_precision(self):self.assertIsNone(classification([0,1],[.1,.2],.5)['precision'])
    def test_no_negative_specificity(self):self.assertIsNone(classification([1,1],[.9,.8],.5)['specificity'])
    def test_threshold_inclusive(self):self.assertEqual(classification([1],[.5],.5)['sensitivity'],1)
    def test_one_to_one(self):self.assertEqual(detection({'a':[p(),p(score=.8)]},{'a':[[0,0,10,10]]},.5)['tp'],1)
    def test_duplicate_false_positive(self):self.assertEqual(detection({'a':[p(),p(score=.8)]},{'a':[[0,0,10,10]]},.5)['fp'],1)
    def test_no_prediction(self):self.assertEqual(detection({'a':[]},{'a':[[0,0,10,10]]},.5)['fn'],1)
    def test_no_reference(self):self.assertEqual(detection({'a':[p()]},{'a':[]},.5)['fp'],1)
    def test_just_below_threshold(self):self.assertEqual(detection({'a':[p(score=.499)]},{'a':[[0,0,10,10]]},.5)['tp'],0)
    def test_perfect_ap(self):self.assertEqual(ap({'a':[p()]},{'a':[[0,0,10,10]]},.5),1)
    def test_empty_ap(self):self.assertEqual(ap({'a':[]},{'a':[[0,0,10,10]]},.5),0)
    def test_ap_no_gt(self):self.assertIsNone(ap({'a':[p()]},{'a':[]},.5))
    def test_fp_before_tp_ap(self):self.assertAlmostEqual(ap({'a':[p([30,30,40,40],.95),p()]},{'a':[[0,0,10,10]]},.5),.5)
    def test_low_score_cannot_steal_match(self):self.assertEqual(match_trace([p(score=.1),p(score=.9)],[[0,0,10,10]])[1].tolist(),[True,False])
    def test_infeasible_recall_target(self):self.assertIsNone(operating_points({'a':[]},{'a':[[0,0,10,10]]})[0]['recall_at_least_80'])
    def test_coco_random_reference(self):
        rng=np.random.default_rng(901);ref={};pred={}
        for k in ['a','b','c']:
            boxes=[];detections=[]
            for i in range(7):
                xy=rng.uniform(0,200,2);wh=rng.uniform(10,80,2);box=np.r_[xy,xy+wh];boxes.append(box.tolist())
                detections.append(p((box+rng.normal(0,4,4)).tolist(),float(rng.uniform(.2,.95))))
                detections.append(p([400+i*12,0,410+i*12,10],float(rng.uniform(.01,.4))))
            ref[k]=boxes;pred[k]=detections
        ours=map_metrics(pred,ref);official=coco_metrics(pred,ref)
        for key in official:self.assertAlmostEqual(ours[key],official[key],places=10)

class DataIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.df=pd.read_csv(ROOT/'data/manifest.csv');cls.ann=json.loads((ROOT/'data/all_annotators.json').read_text())
    def test_split_counts(self):self.assertEqual(self.df.split.value_counts().to_dict(),{'train':60,'val':20,'test':20})
    def test_unique_ids(self):self.assertEqual(self.df.case_id.nunique(),100)
    def test_unique_hashes(self):self.assertEqual(self.df.sha256.nunique(),100)
    def test_e0_counts(self):self.assertEqual(sum(map(len,self.ann['E0'].values())),269)
    def test_all_image_hashes(self):
        for r in self.df.itertuples():self.assertEqual(sha(ROOT/'data/images'/r.split/r.case_id),r.sha256)
    def test_single_caries_class(self):self.assertEqual(yaml.safe_load((ROOT/'data/development.yaml').read_text())['names'],{0:'suspected_caries'})
    def test_no_test_in_training_yaml(self):self.assertNotIn('test',yaml.safe_load((ROOT/'data/development.yaml').read_text()))
    def test_labels_normalized(self):
        for path in (ROOT/'data/labels').rglob('*.txt'):
            for line in path.read_text().splitlines():
                cls,*v=map(float,line.split());self.assertEqual(cls,0);self.assertTrue(all(0<=x<=1 for x in v));self.assertTrue(v[2]>0 and v[3]>0)
    def test_label_counts(self):
        for r in self.df.itertuples():self.assertEqual(len((ROOT/'data/labels'/r.split/r.case_id.replace('.png','.txt')).read_text().splitlines()),r.box_count)
    def test_boxes_in_image(self):
        for r in self.df.itertuples():
            for x1,y1,x2,y2 in self.ann['E0'][r.case_id]:self.assertTrue(0<=x1<x2<=r.width and 0<=y1<y2<=r.height)
    def test_reference_readers_not_disease_classes(self):self.assertEqual(set(self.ann),{'E0','E1','E2','E3','E4','N1','N2','N3'})
    def test_manifest_preserved(self):self.assertEqual(sha(ROOT/'data/manifest.csv'),json.loads((ROOT/'data/provenance.json').read_text())['manifest_sha256'])
    def test_baseline_weights_preserved(self):self.assertEqual(sha(ROOT/'models/v4_baseline.pt'),json.loads((ROOT/'data/provenance.json').read_text())['prior_baseline_sha256'])

if __name__=='__main__':unittest.main(verbosity=2)
