import os
import librosa
from config import SR, ANIMAL_SOUND_DIR
from database import get_db_connection
from extract_audio_features import get_features

# Biến toàn cục để theo dõi tiến độ indexing (dùng cho API)
indexing_status = {"running": False, "progress": 0, "total": 0, "message": "", "done": False, "error": None}

def run_indexing(base_dir=ANIMAL_SOUND_DIR):
    global indexing_status
    indexing_status = {"running": True, "progress": 0, "total": 0, "message": "Connecting to database...", "done": False, "error": None}
    
    try:
        db = get_db_connection()
        cursor = db.cursor()
        
        # 1. XÓA BẢNG CŨ VÀ TẠO BẢNG MỚI (Thêm cột window_index)
        print("Đang cấu hình lại CSDL...")
        cursor.execute("DROP TABLE IF EXISTS audio_features")
        cursor.execute("""
        CREATE TABLE audio_features (
            id INT AUTO_INCREMENT PRIMARY KEY,
            file_path VARCHAR(255),
            window_index INT,
            label VARCHAR(100),
            mfcc_mean_1 FLOAT, mfcc_mean_2 FLOAT, mfcc_mean_3 FLOAT, mfcc_mean_4 FLOAT,
            mfcc_mean_5 FLOAT, mfcc_mean_6 FLOAT, mfcc_mean_7 FLOAT, mfcc_mean_8 FLOAT,
            mfcc_mean_9 FLOAT, mfcc_mean_10 FLOAT, mfcc_mean_11 FLOAT, mfcc_mean_12 FLOAT, mfcc_mean_13 FLOAT,
            mfcc_std_1 FLOAT, mfcc_std_2 FLOAT, mfcc_std_3 FLOAT, mfcc_std_4 FLOAT,
            mfcc_std_5 FLOAT, mfcc_std_6 FLOAT, mfcc_std_7 FLOAT, mfcc_std_8 FLOAT,
            mfcc_std_9 FLOAT, mfcc_std_10 FLOAT, mfcc_std_11 FLOAT, mfcc_std_12 FLOAT, mfcc_std_13 FLOAT,
            centroid_mean FLOAT, centroid_std FLOAT,
            rolloff_mean FLOAT, rolloff_std FLOAT,
            bandwidth_mean FLOAT, bandwidth_std FLOAT,
            zcr_mean FLOAT, zcr_std FLOAT,
            UNIQUE KEY unique_window (file_path, window_index)
        )
        """)
        db.commit()
        
        insert_query = """
        INSERT IGNORE INTO audio_features 
        (file_path, window_index, label,
        mfcc_mean_1, mfcc_mean_2, mfcc_mean_3, mfcc_mean_4, mfcc_mean_5, mfcc_mean_6, mfcc_mean_7, mfcc_mean_8, mfcc_mean_9, mfcc_mean_10, mfcc_mean_11, mfcc_mean_12, mfcc_mean_13,
        mfcc_std_1, mfcc_std_2, mfcc_std_3, mfcc_std_4, mfcc_std_5, mfcc_std_6, mfcc_std_7, mfcc_std_8, mfcc_std_9, mfcc_std_10, mfcc_std_11, mfcc_std_12, mfcc_std_13,
        centroid_mean, centroid_std, rolloff_mean, rolloff_std, bandwidth_mean, bandwidth_std, zcr_mean, zcr_std)
        VALUES (%s, %s, %s, """ + ", ".join(["%s"] * 34) + ")"

        # 2. QUÉT TRỰC TIẾP CÁC THƯ MỤC _Processed
        processed_dirs = []
        for folder_name in os.listdir(base_dir):
            if folder_name.endswith("_Processed"):
                animal_name = folder_name.replace("_Processed", "")
                input_dir = os.path.join(base_dir, folder_name)
                wav_files = [f for f in os.listdir(input_dir) if f.endswith(".wav")]
                if wav_files:
                    processed_dirs.append((animal_name, input_dir, wav_files))
        
        total_files = sum(len(wavs) for _, _, wavs in processed_dirs)
        indexing_status["total"] = total_files
        processed = 0
        saved_windows = 0

        # CẤU HÌNH CỬA SỔ TRƯỢT
        WINDOW_SEC = 1.0
        HOP_SEC = 0.5
        window_samples = int(WINDOW_SEC * SR)
        hop_samples = int(HOP_SEC * SR)

        print(f"Bắt đầu Indexing {total_files} files...")

        for animal_name, input_dir, wav_files in processed_dirs:
            indexing_status["message"] = f"Đang trích xuất đặc trưng {animal_name}..."
            batch = []
            
            for file_name in wav_files:
                file_path = os.path.join(input_dir, file_name)
                norm_file_path = file_path.replace('\\', '/')
                
                try:
                    # Tải file âm thanh đã sạch
                    y, sr = librosa.load(file_path, sr=SR)
                    
                    # ========================================================
                    # [FIX LỖI]: XỬ LÝ FILE ÂM THANH QUÁ NGẮN (< 1 GIÂY)
                    # ========================================================
                    if len(y) < window_samples:
                        # Tự động chèn khoảng lặng vào 2 đầu cho đủ 1 cửa sổ
                        y = librosa.util.pad_center(y, size=window_samples)
                    
                    # 3. THỰC THI CẮT CỬA SỔ
                    start_sample = 0
                    window_idx = 0
                    
                    while start_sample + window_samples <= len(y):
                        y_segment = y[start_sample : start_sample + window_samples]
                        features = get_features(y_segment, SR)
                        
                        if features is not None and len(features) == 34:
                            row = (norm_file_path, window_idx, animal_name) + tuple(float(v) for v in features)
                            batch.append(row)
                            
                        start_sample += hop_samples
                        window_idx += 1
                        
                except Exception as e:
                    print(f"Lỗi khi xử lý {file_name}: {e}")
                
                processed += 1
                indexing_status["progress"] = processed

                # Đẩy vào DB mỗi khi gom đủ 500 cửa sổ để tránh đầy RAM
                if len(batch) >= 500:
                    cursor.executemany(insert_query, batch)
                    db.commit()
                    saved_windows += cursor.rowcount
                    batch = []

            # Đẩy nốt phần còn dư của loài vật đó
            if batch:
                cursor.executemany(insert_query, batch)
                db.commit()
                saved_windows += cursor.rowcount

        cursor.close()
        db.close()
        
        indexing_status["message"] = f"Done! {total_files} files tạo ra {saved_windows} windows."
        indexing_status["done"] = True
        indexing_status["running"] = False
        print("="*40)
        print(indexing_status["message"])

    except Exception as e:
        import traceback
        traceback.print_exc()
        indexing_status["error"] = str(e)
        indexing_status["running"] = False
        indexing_status["message"] = f"Error: {e}"

if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    run_indexing()