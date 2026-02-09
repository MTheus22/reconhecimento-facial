#!/usr/bin/env python3
"""Quick validation script to check if the system is properly configured."""

import sys
from pathlib import Path


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('inspireface', 'inspireface'),
        ('pymilvus', 'pymilvus')
    ]
    
    missing = []
    
    for module_name, package_name in required_packages:
        try:
            __import__(module_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} (missing)")
            missing.append(package_name)
    
    if missing:
        print(f"\n✗ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def check_directories():
    """Check if required directories exist."""
    print("\nChecking directories...")
    
    from src.config import EVENT_PHOTOS_DIR, QUERY_PHOTOS_DIR, MODELS_DIR
    
    dirs = [
        ('Event photos', EVENT_PHOTOS_DIR),
        ('Query photos', QUERY_PHOTOS_DIR),
        ('Models', MODELS_DIR)
    ]
    
    all_exist = True
    for name, dir_path in dirs:
        if dir_path.exists():
            print(f"  ✓ {name}: {dir_path}")
        else:
            print(f"  ✗ {name}: {dir_path} (missing)")
            all_exist = False
    
    return all_exist


def check_inspireface():
    """Check if InspireFace is working."""
    print("\nChecking InspireFace...")
    
    try:
        import inspireface as isf
        
        # Try to create a session
        opt = isf.HF_ENABLE_FACE_RECOGNITION
        session = isf.InspireFaceSession(opt, isf.HF_DETECT_MODE_ALWAYS_DETECT)
        
        print("  ✓ InspireFace session created successfully")
        return True
    except Exception as e:
        print(f"  ✗ InspireFace error: {e}")
        return False


def check_milvus():
    """Check if Milvus is working."""
    print("\nChecking Milvus...")
    
    try:
        from pymilvus import MilvusClient
        
        # Try to create a client
        test_db = "/tmp/test_milvus.db"
        client = MilvusClient(test_db)
        
        print("  ✓ Milvus client created successfully")
        
        # Clean up
        import os
        if os.path.exists(test_db):
            os.remove(test_db)
        
        return True
    except Exception as e:
        print(f"  ✗ Milvus error: {e}")
        return False


def main():
    """Run all validation checks."""
    print("="*50)
    print("Face Recognition System - Validation")
    print("="*50)
    print()
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Directories", check_directories),
        ("InspireFace", check_inspireface),
        ("Milvus", check_milvus)
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Unexpected error in {name}: {e}")
            results.append((name, False))
        print()
    
    # Summary
    print("="*50)
    print("Validation Summary")
    print("="*50)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
        if not passed:
            all_passed = False
    
    print()
    
    if all_passed:
        print("✓ All checks passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Add event photos to event_photos/")
        print("2. Run: python main.py index")
        print("3. Run: python main.py search query_photos/photo.jpg")
        return 0
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
