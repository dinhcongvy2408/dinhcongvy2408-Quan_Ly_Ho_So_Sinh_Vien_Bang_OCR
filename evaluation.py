import re
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import Counter


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản để so sánh: loại bỏ khoảng trắng thừa, chuyển về chữ thường."""
    if not text:
        return ""
    # Loại bỏ khoảng trắng thừa và chuyển về chữ thường
    text = re.sub(r'\s+', ' ', text.strip().lower())
    return text


def character_level_comparison(ground_truth: str, ocr_result: str) -> Dict[str, any]:
    """So sánh ở mức ký tự và tính các metrics."""
    gt_norm = normalize_text(ground_truth)
    ocr_norm = normalize_text(ocr_result)
    
    # Tạo danh sách ký tự (bao gồm cả khoảng trắng)
    gt_chars = list(gt_norm)
    ocr_chars = list(ocr_norm)
    
    # Tính toán Levenshtein distance và các metrics
    max_len = max(len(gt_chars), len(ocr_chars))
    if max_len == 0:
        return {
            "accuracy": 1.0,
            "correct_chars": 0,
            "total_chars": 0,
            "errors": 0,
            "error_rate": 0.0,
        }
    
    # Tính số ký tự đúng
    min_len = min(len(gt_chars), len(ocr_chars))
    correct = sum(1 for i in range(min_len) if gt_chars[i] == ocr_chars[i])
    
    # Tính số lỗi (insertions, deletions, substitutions)
    errors = levenshtein_distance(gt_norm, ocr_norm)
    total_chars = len(gt_chars)
    accuracy = correct / total_chars if total_chars > 0 else 0.0
    error_rate = errors / total_chars if total_chars > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "correct_chars": correct,
        "total_chars": total_chars,
        "errors": errors,
        "error_rate": error_rate,
        "ground_truth_length": len(gt_chars),
        "ocr_length": len(ocr_chars),
    }


def levenshtein_distance(s1: str, s2: str) -> int:
    """Tính khoảng cách Levenshtein giữa hai chuỗi."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def word_level_comparison(ground_truth: str, ocr_result: str) -> Dict[str, any]:
    """So sánh ở mức từ và tính các metrics."""
    gt_norm = normalize_text(ground_truth)
    ocr_norm = normalize_text(ocr_result)
    
    gt_words = gt_norm.split()
    ocr_words = ocr_norm.split()
    
    if len(gt_words) == 0:
        return {
            "word_accuracy": 1.0 if len(ocr_words) == 0 else 0.0,
            "correct_words": 0,
            "total_words": 0,
            "word_errors": len(ocr_words),
        }
    
    # Tính số từ đúng
    min_len = min(len(gt_words), len(ocr_words))
    correct_words = sum(1 for i in range(min_len) if gt_words[i] == ocr_words[i])
    
    # Tính số từ sai
    word_errors = abs(len(gt_words) - len(ocr_words))
    for i in range(min_len):
        if gt_words[i] != ocr_words[i]:
            word_errors += 1
    
    word_accuracy = correct_words / len(gt_words) if len(gt_words) > 0 else 0.0
    
    return {
        "word_accuracy": word_accuracy,
        "correct_words": correct_words,
        "total_words": len(gt_words),
        "word_errors": word_errors,
        "ground_truth_words": len(gt_words),
        "ocr_words": len(ocr_words),
    }


def build_confusion_matrix_char_level(ground_truth: str, ocr_result: str) -> Tuple[np.ndarray, List[str]]:
    """Xây dựng confusion matrix ở mức ký tự.
    
    Returns:
        (matrix, labels): Ma trận confusion và danh sách nhãn ký tự
    """
    gt_norm = normalize_text(ground_truth)
    ocr_norm = normalize_text(ocr_result)
    
    # Lấy tất cả ký tự duy nhất
    all_chars = set(gt_norm + ocr_norm)
    if not all_chars:
        return np.array([[0]]), ['']
    
    # Sắp xếp để có thứ tự nhất quán
    char_list = sorted(list(all_chars))
    char_to_idx = {char: idx for idx, char in enumerate(char_list)}
    
    # Khởi tạo ma trận
    n = len(char_list)
    matrix = np.zeros((n, n), dtype=int)
    
    # So khớp ký tự theo vị trí
    min_len = min(len(gt_norm), len(ocr_norm))
    for i in range(min_len):
        gt_char = gt_norm[i]
        ocr_char = ocr_norm[i]
        if gt_char in char_to_idx and ocr_char in char_to_idx:
            matrix[char_to_idx[gt_char]][char_to_idx[ocr_char]] += 1
    
    return matrix, char_list


def build_confusion_matrix_word_level(ground_truth: str, ocr_result: str) -> Tuple[np.ndarray, List[str]]:
    """Xây dựng confusion matrix ở mức từ.
    
    Returns:
        (matrix, labels): Ma trận confusion và danh sách nhãn từ
    """
    gt_norm = normalize_text(ground_truth)
    ocr_norm = normalize_text(ocr_result)
    
    gt_words = gt_norm.split()
    ocr_words = ocr_norm.split()
    
    # Lấy tất cả từ duy nhất
    all_words = set(gt_words + ocr_words)
    if not all_words:
        return np.array([[0]]), ['']
    
    # Sắp xếp để có thứ tự nhất quán
    word_list = sorted(list(all_words))
    word_to_idx = {word: idx for idx, word in enumerate(word_list)}
    
    # Khởi tạo ma trận
    n = len(word_list)
    matrix = np.zeros((n, n), dtype=int)
    
    # So khớp từ theo vị trí
    min_len = min(len(gt_words), len(ocr_words))
    for i in range(min_len):
        gt_word = gt_words[i]
        ocr_word = ocr_words[i]
        if gt_word in word_to_idx and ocr_word in word_to_idx:
            matrix[word_to_idx[gt_word]][word_to_idx[ocr_word]] += 1
    
    return matrix, word_list


def calculate_metrics(ground_truth: str, ocr_result: str) -> Dict[str, any]:
    """Tính toán tất cả các metrics đánh giá OCR."""
    char_metrics = character_level_comparison(ground_truth, ocr_result)
    word_metrics = word_level_comparison(ground_truth, ocr_result)
    
    # Tính precision, recall, F1 (ở mức từ)
    tp = word_metrics["correct_words"]
    fp = max(0, word_metrics["ocr_words"] - word_metrics["correct_words"])
    fn = max(0, word_metrics["ground_truth_words"] - word_metrics["correct_words"])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        **char_metrics,
        **word_metrics,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }

