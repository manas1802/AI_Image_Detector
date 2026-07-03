"""
Production AI Image Detector using Ateeq's model
99.2% accuracy - Best available model!
Model: Ateeqq/ai-vs-human-image-detector
"""

import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np
import argparse


class AteeqAIDetector:
    """
    State-of-the-art AI Image Detector using Ateeq's SigLIP model
    Achieves 99.2% accuracy on test set
    """
    
    def __init__(self, device=None):
        MODEL_IDENTIFIER = "Ateeqq/ai-vs-human-image-detector"
        
        # Setup device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        print(f"🔧 Loading Ateeq's AI Detector on {self.device}...")
        print(f"   Model: {MODEL_IDENTIFIER}")
        print(f"   Test Accuracy: 99.2%")
        print(f"   Supports: Midjourney v6.1, Flux 1.1 Pro, SD 3.5, GPT-4o, etc.\n")
        
        try:
            # Load processor and model
            print("📦 Loading processor...")
            self.processor = AutoImageProcessor.from_pretrained(MODEL_IDENTIFIER)
            
            print("📦 Loading model...")
            self.model = SiglipForImageClassification.from_pretrained(MODEL_IDENTIFIER)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print("✅ Model loaded successfully!\n")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def predict_single(self, image_path):
        """
        Predict a single image
        
        Returns:
            dict with prediction, confidence, and scores
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=-1)
            
            # Get predictions
            # Model outputs: 0=ai, 1=human
            ai_score = probs[0][0].item()
            human_score = probs[0][1].item()
            
            predicted_class = "AI-Generated" if ai_score > human_score else "Real"
            confidence = max(ai_score, human_score)
            
            return {
                'image': str(Path(image_path).name),
                'prediction': predicted_class,
                'confidence': float(confidence),
                'scores': {
                    'ai': float(ai_score),
                    'human': float(human_score)
                }
            }
            
        except Exception as e:
            return {
                'image': str(Path(image_path).name),
                'error': str(e)
            }
    
    def predict_batch(self, image_paths, batch_size=16, save_interval=100):
        """
        Predict multiple images with batching
        
        Args:
            image_paths: List of image paths
            batch_size: Number of images to process at once
            save_interval: Save intermediate results every N images
        """
        results = []
        
        print(f"📊 Processing {len(image_paths)} images...")
        print(f"⚙️  Batch size: {batch_size}\n")
        
        with tqdm(total=len(image_paths), desc="Classifying") as pbar:
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                
                # Process each image in batch
                for img_path in batch_paths:
                    result = self.predict_single(img_path)
                    results.append(result)
                    pbar.update(1)
        
        return results
    
    def evaluate(self, image_dir, ground_truth_path=None):
        """
        Evaluate on a dataset
        
        Args:
            image_dir: Directory containing images
            ground_truth_path: Optional path to ground truth JSON
        """
        image_dir = Path(image_dir)
        
        # Get all images
        image_paths = list(image_dir.glob('*.jpg')) + \
                      list(image_dir.glob('*.png')) + \
                      list(image_dir.glob('*.jpeg'))
        
        if not image_paths:
            print(f"❌ No images found in {image_dir}")
            return None
        
        print(f"🖼️  Found {len(image_paths)} images\n")
        
        # Predict all images
        results = self.predict_batch(image_paths)
        
        # Calculate statistics
        valid_results = [r for r in results if 'error' not in r]
        ai_count = sum(1 for r in valid_results if r['prediction'] == 'AI-Generated')
        real_count = len(valid_results) - ai_count
        
        if valid_results:
            avg_confidence = np.mean([r['confidence'] for r in valid_results])
        else:
            avg_confidence = 0
        
        # Print summary
        print("\n" + "="*80)
        print("📊 CLASSIFICATION SUMMARY")
        print("="*80)
        print(f"Total images: {len(valid_results)}")
        print(f"AI-Generated: {ai_count} ({ai_count/len(valid_results)*100:.1f}%)")
        print(f"Real (Human): {real_count} ({real_count/len(valid_results)*100:.1f}%)")
        print(f"Average confidence: {avg_confidence:.1%}")
        print(f"Errors: {len(results) - len(valid_results)}")
        
        # Calculate accuracy if ground truth available
        if ground_truth_path and Path(ground_truth_path).exists():
            with open(ground_truth_path, 'r') as f:
                ground_truth = json.load(f)
            
            correct = 0
            total = 0
            tp, tn, fp, fn = 0, 0, 0, 0
            
            for result in valid_results:
                if result['image'] in ground_truth:
                    true_label = ground_truth[result['image']]['label']
                    pred_label = 1 if result['prediction'] == 'AI-Generated' else 0
                    
                    if true_label == pred_label:
                        correct += 1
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
            
            if total > 0:
                accuracy = correct / total
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                print("\n" + "="*80)
                print("🎯 ACCURACY METRICS (Ground Truth Comparison)")
                print("="*80)
                print(f"Images with ground truth: {total}")
                print(f"Accuracy: {accuracy:.1%} ({correct}/{total})")
                print(f"Precision: {precision:.1%}")
                print(f"Recall: {recall:.1%}")
                print(f"F1-Score: {f1:.1%}")
                print(f"\nConfusion Matrix:")
                print(f"  True Positives (AI correctly detected):  {tp}")
                print(f"  True Negatives (Real correctly detected): {tn}")
                print(f"  False Positives (Real misclassified as AI): {fp}")
                print(f"  False Negatives (AI misclassified as Real): {fn}")
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description='Ateeq AI Image Detector - 99.2% Accuracy'
    )
    parser.add_argument('--input', type=str, required=True,
                       help='Input directory with images')
    parser.add_argument('--output', type=str, default='ateeq_results.json',
                       help='Output JSON file')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for processing')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda', 'mps'],
                       help='Device to use (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = AteeqAIDetector(device=args.device)
    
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
        print("📝 Sample Predictions:")
        print("="*80)
        for i, result in enumerate(valid_results[:15], 1):
            emoji = "🤖" if result['prediction'] == 'AI-Generated' else "📷"
            print(f"{i:2d}. {emoji} {result['image']:40s} → {result['prediction']:14s} "
                  f"({result['confidence']:.1%})")


if __name__ == "__main__":
    main()