"""Focused checks for the evaluation mistakes corrected in this edition."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autoencoder import (make_splits, NoisyFaces, psnr_per_image, gaussian_baseline,
                         evaluate_mse, fit, DenoisingAutoencoder, load_checkpoint)


class EvaluationTests(unittest.TestCase):
    def test_disjoint_reproducible_complete_split(self):
        images=torch.arange(40.).view(40,1,1,1)
        a=make_splits(images,42)
        self.assertEqual(a,make_splits(images,42))
        self.assertNotEqual(a,make_splits(images,43))
        flat=sum(a.values(),[])
        self.assertEqual(sorted(flat),list(range(40)))
        self.assertEqual([len(a[k]) for k in ['train','validation','test']],[28,6,6])

    def test_reject_exact_duplicate_images(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            make_splits(torch.zeros(40,1,1,1))

    def test_fixed_noise_independent_of_global_rng_and_access_order(self):
        clean=torch.full((5,1,8,8),.5)
        ds=NoisyFaces(clean,fixed_seed=44)
        first=ds[2][0].clone()
        torch.randn(100)
        other=NoisyFaces(clean,fixed_seed=44)
        self.assertTrue(torch.equal(first,ds[2][0]))
        self.assertTrue(torch.equal(first,other[2][0]))
        self.assertFalse(torch.equal(first,NoisyFaces(clean,fixed_seed=45)[2][0]))
        self.assertTrue(torch.equal(clean[2],ds[2][1]))

    def test_training_noise_is_fresh_and_clipped(self):
        ds=NoisyFaces(torch.full((2,1,16,16),.5),sigma=10)
        a,b=ds[0][0],ds[0][0]
        self.assertFalse(torch.equal(a,b))
        self.assertGreaterEqual(a.min().item(),0)
        self.assertLessEqual(a.max().item(),1)

    def test_psnr_known_values_and_correct_averaging(self):
        target=torch.zeros(2,1,2,2)
        prediction=torch.stack([torch.full((1,2,2),.1),torch.full((1,2,2),1.)])
        torch.testing.assert_close(psnr_per_image(prediction,target),torch.tensor([20.,0.]))
        self.assertAlmostEqual(psnr_per_image(prediction,target).mean().item(),10.)
        self.assertTrue(torch.isinf(psnr_per_image(target,target)).all())

    def test_mse_weights_last_batch_by_pixels(self):
        x=torch.tensor([1.,1.,3.]).view(3,1,1,1)
        loader=DataLoader(TensorDataset(x,torch.zeros_like(x)),batch_size=2)
        self.assertAlmostEqual(evaluate_mse(nn.Identity(),loader),11/3)

    def test_gaussian_preserves_constant_and_known_impulse(self):
        x=torch.full((2,1,8,8),.7)
        torch.testing.assert_close(gaussian_baseline(x),x)
        impulse=torch.zeros(1,1,7,7); impulse[0,0,3,3]=1
        result=gaussian_baseline(impulse)
        self.assertEqual(result[0,0,3,3].item(),.25)
        self.assertEqual(result.sum().item(),1.)

    def test_fit_restores_best_validation_epoch(self):
        model=nn.Linear(1,1)
        loader=DataLoader(TensorDataset(torch.ones(4,1),torch.zeros(4,1)),batch_size=2)
        snapshots=[]
        def validation_score(current, _):
            snapshots.append({k:v.clone() for k,v in current.state_dict().items()})
            return [.1,.3,.2][len(snapshots)-1]
        with patch('autoencoder.evaluate_mse',side_effect=validation_score):
            history,best=fit(model,loader,loader,epochs=3)
        self.assertEqual(best,1)
        self.assertEqual(len(history),3)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,snapshots[0][key],rtol=0,atol=0)

    def test_inference_does_not_update_batchnorm_and_checkpoint_roundtrip(self):
        model=DenoisingAutoencoder().eval()
        x=torch.rand(4,1,32,32)
        initial=model.encoder[2].running_mean.clone()
        with torch.no_grad(): y=model(x)
        self.assertEqual(y.shape,x.shape)
        self.assertTrue(torch.equal(initial,model.encoder[2].running_mean))
        self.assertTrue(((y>=0)&(y<=1)).all())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            torch.save({'format_version':1,'config':{'latent_dim':128},
                        'state_dict':model.state_dict()},path)
            reloaded,_=load_checkpoint(path)
            with torch.no_grad(): torch.testing.assert_close(reloaded(x),y,rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
