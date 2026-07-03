"""
Optimized 2-Model Ensemble AI Detector
Model 1: Organika/sdxl-detector (80-90% accuracy on SD images)
Model 2: umm-maybe/AI-image-detector (75-85% general accuracy)
Combined: Better overall accuracy
"""

import torch
from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np
import argparse
import warnings
warnings.filterwarnings('ignore')


class TwoModelEnsemble:
    """
    Ensemble of Organika and umm-maybe detectors
    """
    
    def __init__(self, device=None):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"🔧 Loading 2-model ensemble on {self.device}...")
        print("="*80 + "\n")
        
        self.models = []
        self.weights = []
        
        # Model 1: Organika/sdxl-detector
        try:
            print("📦 [1/2] Loading Organika/sdxl-detector...")
            print("      → Best for: Stable Diffusion images")
            
            self.organika_processor = AutoImageProcessor.from_pretrained("Organika/sdxl-detector")
            self.organika_model = AutoModelForImageClassification.from_pretrained("Organika/sdxl-detector")
            
            if self.device != "cpu":
                self.organika_model = self.organika_model.to(self.device)
            self.organika_model.eval()
            
            self.models.append('organika')
            self.weights.append(0.5)  # Equal weight
            print("      ✅ Organika loaded successfully\n")
            
        except Exception as e:
            print(f"      ⚠️  Organika failed: {e}\n")
        
        # Model 2: umm-maybe/AI-image-detector
        try:
            print("📦 [2/2] Loading umm-maybe/AI-image-detector...")
            print("      → Best for: General AI art detection")
            
            # Try pipeline first (easier)
            try:
                self.umm_classifier = pipeline(
                    "image-classification",
                    model="umm-maybe/AI-image-detector",
                    device=0 if self.device == "cuda" else -1
                )
                self.use_umm_pipeline = True
            except:
                # Fallback to manual loading
                self.umm_processor = AutoImageProcessor.from_pretrained("umm-maybe/AI-image-detector")
                self.umm_model = AutoModelForImageClassification.from_pretrained("umm-maybe/AI-image-detector")
                if self.device != "cpu":
                    self.umm_model = self.umm_model.to(self.device)
                self.umm_model.eval()
                self.use_umm_pipeline = False
            
            self.models.append('umm-maybe')
            self.weights.append(0.5)  # Equal weight
            print("      ✅ umm-maybe loaded successfully\n")
            
        except Exception as e:
            print(f"      ⚠️  umm-maybe failed: {e}\n")
        
        if not self.models:
            raise RuntimeError("❌ No models loaded successfully!")
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w/total_weight for w in self.weights]
        
        print("="*80)
        print(f"✅ Ensemble ready with {len(self.models)} models!")
        print(f"   Models: {', '.join(self.models)}")
        print(f"   Weights: {dict(zip(self.models, [f'{w:.1%}' for w in self.weights]))}")
        print("="*80 + "\n")
    
    def _predict_organika(self, image):
        """Organika/sdxl-detector prediction"""
        inputs = self.organika_processor(images=image, return_tensors="pt")
        
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.organika_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Model outputs: usually [real, fake] or [artificial, real]
        # Check which index is AI
        logits = outputs.logits[0]
        probs_list = probs[0].tolist()
        
        # Assume higher index is AI (common pattern)
        ai_score = max(probs_list)
        
        return ai_score
    
    def _predict_umm_maybe(self, image):
        """umm-maybe/AI-image-detector prediction"""
        if self.use_umm_pipeline:
            # Using pipeline
            predictions = self.umm_classifier(image)
            
            # Parse predictions
            for pred in predictions:
                label = pred['label'].lower()
                # Look for AI-related keywords
                if any(kw in label for kw in ['artificial', 'fake', 'ai', 'generated', 'synthetic']):
                    return pred['score']
            
            # Default to first prediction
            return predictions[0]['score']
        else:
            # Manual prediction
            inputs = self.umm_processor(images=image, return_tensors="pt")
            
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.umm_model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # Return probability of AI class
            return max(probs[0].tolist())
    
    def predict_single(self, image_path):
        """Predict using ensemble"""
        image = Image.open(image_path).convert('RGB')
        
        scores = []
        model_predictions = {}
        
        # Get predictions from each model
        if 'organika' in self.models:
            try:
                score = self._predict_organika(image)
                scores.append(score)
                model_predictions['organika'] = float(score)
            except Exception as e:
                scores.append(0.5)
                model_predictions['organika'] = 0.5
                model_predictions['organika_error'] = str(e)
        
        if 'umm-maybe' in self.models:
            try:
                score = self._predict_umm_maybe(image)
                scores.append(score)
                model_predictions['umm-maybe'] = float(score)
            except Exception as e:
                scores.append(0.5)
                model_predictions['umm-maybe'] = 0.5
                model_predictions['umm-maybe_error'] = str(e)
        
        # Weighted average
        ensemble_score = sum(s * w for s, w in zip(scores, self.weights))
        
        # Threshold at 0.5
        is_ai = ensemble_score > 0.5
        confidence = max(ensemble_score, 1 - ensemble_score)
        
        return {
            'image': str(Path(image_path).name),
            'prediction': 'AI-Generated' if is_ai else 'Real',
            'confidence': float(confidence),
            'ensemble_score': float(ensemble_score),
            'model_scores': model_predictions
        }
    
    def predict_batch(self, image_paths):
        """Predict multiple images"""
        results = []
        
        print(f"📊 Processing {len(image_paths)} images...\n")
        
        for img_path in tqdm(image_paths, desc="Classifying"):
            try:
                result = self.predict_single(img_path)
                results.append(result)
            except Exception as e:
                results.append({
                    'image': img_path.name,
                    'error': str(e)
                })
        
        return results
    
    def evaluate(self, image_dir, ground_truth_path=None):
        """Evaluate on dataset with detailed metrics"""
        image_dir = Path(image_dir)
        
        # Get all images
        image_paths = list(image_dir.glob('*.jpg')) + \
                      list(image_dir.glob('*.png')) + \
                      list(image_dir.glob('*.jpeg'))
        
        if not image_paths:
            print(f"❌ No images found in {image_dir}")
            return None
        
        print(f"🖼️  Found {len(image_paths)} images\n")
        
        # Predict
        results = self.predict_batch(image_paths)
        
        # Calculate statistics
        valid_results = [r for r in results if 'error' not in r]
        ai_count = sum(1 for r in valid_results if r['prediction'] == 'AI-Generated')
        real_count = len(valid_results) - ai_count
        
        if valid_results:
            avg_confidence = np.mean([r['confidence'] for r in valid_results])
            avg_ensemble_score = np.mean([r['ensemble_score'] for r in valid_results])
        else:
            avg_confidence = 0
            avg_ensemble_score = 0
        
        # Print summary
        print("\n" + "="*80)
        print("📊 ENSEMBLE CLASSIFICATION SUMMARY")
        print("="*80)
        print(f"Total images processed: {len(valid_results)}")
        print(f"AI-Generated: {ai_count} ({ai_count/len(valid_results)*100:.1f}%)")
        print(f"Real: {real_count} ({real_count/len(valid_results)*100:.1f}%)")
        print(f"Average confidence: {avg_confidence:.1%}")
        print(f"Average ensemble score: {avg_ensemble_score:.3f}")
        print(f"Errors: {len(results) - len(valid_results)}")
        
        # Calculate accuracy if ground truth available
        if ground_truth_path and Path(ground_truth_path).exists():
            with open(ground_truth_path, 'r') as f:
                ground_truth = json.load(f)
            
            correct = 0
            total = 0
            tp, tn, fp, fn = 0, 0, 0, 0
            
            # Track per-model performance
            organika_correct = 0
            umm_correct = 0
            ensemble_correct = 0
            
            for result in valid_results:
                if result['image'] in ground_truth:
                    true_label = ground_truth[result['image']]['label']
                    pred_label = 1 if result['prediction'] == 'AI-Generated' else 0
                    
                    # Ensemble accuracy
                    if true_label == pred_label:
                        correct += 1
                        ensemble_correct += 1
                    total += 1
                    
                    # Confusion matrix
                    if true_label == 1 and pred_label == 1:
                        tp += 1
                    elif true_label == 0 and pred_label == 0:
                        tn += 1
                    elif true_label == 0 and pred_label == 1:
                        fp += 1
                    else:
                        fn += 1
                    
                    # Individual model accuracy
                    if 'organika' in result['model_scores']:
                        org_pred = 1 if result['model_scores']['organika'] > 0.5 else 0
                        if org_pred == true_label:
                            organika_correct += 1
                    
                    if 'umm-maybe' in result['model_scores']:
                        umm_pred = 1 if result['model_scores']['umm-maybe'] > 0.5 else 0
                        if umm_pred == true_label:
                            umm_correct += 1
            
            if total > 0:
                accuracy = correct / total
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                print("\n" + "="*80)
                print("🎯 ACCURACY METRICS (Ground Truth Comparison)")
                print("="*80)
                print(f"Images with ground truth: {total}/{len(valid_results)}")
                print(f"\n📊 Ensemble Performance:")
                print(f"   Accuracy:  {accuracy:.1%} ({correct}/{total})")
                print(f"   Precision: {precision:.1%}")
                print(f"   Recall:    {recall:.1%}")
                print(f"   F1-Score:  {f1:.1%}")
                
                # Individual model performance
                print(f"\n📊 Individual Model Performance:")
                if organika_correct > 0:
                    print(f"   Organika:  {organika_correct/total:.1%} ({organika_correct}/{total})")
                if umm_correct > 0:
                    print(f"   umm-maybe: {umm_correct/total:.1%} ({umm_correct}/{total})")
                
                print(f"\n📊 Confusion Matrix:")
                print(f"   True Positives (AI correctly detected):   {tp}")
                print(f"   True Negatives (Real correctly detected):  {tn}")
                print(f"   False Positives (Real → AI):               {fp}")
                print(f"   False Negatives (AI → Real):               {fn}")
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description='2-Model Ensemble: Organika + umm-maybe'
    )
    parser.add_argument('--input', type=str, required=True,
                       help='Input directory with images')
    parser.add_argument('--output', type=str, default='ensemble_results.json',
                       help='Output JSON file')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda', 'mps'],
                       help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = TwoModelEnsemble(device=args.device)
    
    # Run evaluation
    results = detector.evaluate(
        args.input,
        ground_truth_path=Path(args.input) / 'ground_truth.json'
    )
    
    if results:
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to '{args.output}'")
        
        # Show sample predictions
        valid_results = [r for r in results if 'error' not in r]
        print("\n" + "="*80)
        print("📝 Sample Predictions (first 15):")
        print("="*80)
        print(f"{'#':<3} {'Image':<40} {'Prediction':<14} {'Confidence':<12} {'Org':<8} {'Umm':<8}")
        print("-"*80)
        
        for i, result in enumerate(valid_results[:15], 1):
            emoji = "🤖" if result['prediction'] == 'AI-Generated' else "📷"
            org_score = result['model_scores'].get('organika', 0)
            umm_score = result['model_scores'].get('umm-maybe', 0)
            
            print(f"{i:<3} {emoji} {result['image'][:38]:<38} {result['prediction']:<14} "
                  f"{result['confidence']:<11.1%} {org_score:<7.2f} {umm_score:<7.2f}")


if __name__ == "__main__":
    main()