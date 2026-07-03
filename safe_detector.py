"""
SAFE AI Image Detector - Complete Working Version
"""

import sys
sys.path.insert(0, 'SAFE')

import torch
from models.resnet import ResNet, Bottleneck
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np
import argparse
from torchvision import transforms


class SAFEDetector:
    """SAFE: Uses actual ResNet from SAFE repo"""
    
    def __init__(self, checkpoint_path, device=None):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print("="*80)
        print("🔬 SAFE AI Image Detector (KDD 2025)")
        print("="*80)
        print(f"Device: {self.device}")
        print("\n📊 SAFE Architecture:")
        print("   - Modified ResNet50 (Bottleneck blocks)")
        print("   - Only layer1 (3 blocks) + layer2 (4 blocks)")
        print("   - 3x3 first conv (not 7x7)")
        print("   - DWT preprocessing")
        print("="*80 + "\n")
        
        # Create SAFE's ResNet with Bottleneck blocks
        print("📦 Creating SAFE model...")
        self.model = ResNet(Bottleneck, [3, 4], num_classes=2)
        
        # Load checkpoint
        print(f"📦 Loading weights from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        self.model.load_state_dict(state_dict, strict=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print("✅ Model loaded!\n")
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def predict_single(self, image_path):
        """Predict single image"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probs, 1)
            
            class_names = ['Real', 'AI-Generated']
            
            return {
                'image': str(Path(image_path).name),
                'prediction': class_names[predicted.item()],
                'confidence': float(confidence.item()),
                'probabilities': {
                    'real': float(probs[0][0].item()),
                    'ai_generated': float(probs[0][1].item())
                }
            }
        except Exception as e:
            return {
                'image': str(Path(image_path).name),
                'error': str(e)
            }
    
    def predict_batch(self, image_paths):
        """Predict multiple images"""
        results = []
        
        print(f"📊 Processing {len(image_paths)} images...\n")
        
        for img_path in tqdm(image_paths, desc="SAFE Classification"):
            result = self.predict_single(img_path)
            results.append(result)
        
        return results
    
    def evaluate(self, image_dir, ground_truth_path=None):
        """Evaluate on dataset"""
        image_dir = Path(image_dir)
        
        image_paths = list(image_dir.glob('*.jpg')) + \
                      list(image_dir.glob('*.png')) + \
                      list(image_dir.glob('*.jpeg'))
        
        if not image_paths:
            print(f"❌ No images found in {image_dir}")
            return None
        
        print(f"🖼️  Found {len(image_paths)} images\n")
        
        results = self.predict_batch(image_paths)
        
        valid_results = [r for r in results if 'error' not in r]
        
        if not valid_results:
            print("❌ No valid predictions!")
            return results
        
        ai_count = sum(1 for r in valid_results if r['prediction'] == 'AI-Generated')
        real_count = len(valid_results) - ai_count
        avg_conf = np.mean([r['confidence'] for r in valid_results])
        
        print("\n" + "="*80)
        print("📊 SAFE RESULTS")
        print("="*80)
        print(f"Total: {len(valid_results)}")
        print(f"AI-Generated: {ai_count} ({ai_count/len(valid_results)*100:.1f}%)")
        print(f"Real: {real_count} ({real_count/len(valid_results)*100:.1f}%)")
        print(f"Avg Confidence: {avg_conf:.1%}")
        
        if ground_truth_path and Path(ground_truth_path).exists():
            with open(ground_truth_path, 'r') as f:
                ground_truth = json.load(f)
            
            correct = 0
            total = 0
            tp, tn, fp, fn = 0, 0, 0, 0
            
            for r in valid_results:
                if r['image'] in ground_truth:
                    true_label = ground_truth[r['image']]['label']
                    pred_label = 1 if r['prediction'] == 'AI-Generated' else 0
                    
                    if true_label == pred_label:
                        correct += 1
                    total += 1
                    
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
                print("🎯 ACCURACY METRICS")
                print("="*80)
                print(f"Accuracy:  {accuracy:.1%} ({correct}/{total})")
                print(f"Precision: {precision:.1%}")
                print(f"Recall:    {recall:.1%}")
                print(f"F1-Score:  {f1:.1%}")
                print(f"\nTP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description='SAFE AI Image Detector')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, default='safe_results.json')
    parser.add_argument('--checkpoint', type=str, 
                       default='SAFE/checkpoint/checkpoint-best.pth')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda', 'mps'])
    
    args = parser.parse_args()
    
    if not Path(args.checkpoint).exists():
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    detector = SAFEDetector(checkpoint_path=args.checkpoint, device=args.device)
    
    results = detector.evaluate(
        args.input,
        ground_truth_path=Path(args.input) / 'ground_truth.json'
    )
    
    if results:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Saved to '{args.output}'")
        
        valid_results = [r for r in results if 'error' not in r]
        if valid_results:
            print("\n" + "="*80)
            print("📝 Sample Predictions:")
            print("="*80)
            for i, r in enumerate(valid_results[:15], 1):
                emoji = "🤖" if r['prediction'] == 'AI-Generated' else "📷"
                print(f"{i:2d}. {emoji} {r['image']:40s} → {r['prediction']:14s} ({r['confidence']:.1%})")


if __name__ == "__main__":
    main()