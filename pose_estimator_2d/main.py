import config
import camera_handler
import pose_estimate
import visualization
import utils
import cv2
import numpy as np
import torch
import time
import threading
import queue
import csv
import os

# キューを定義
frame_queue = queue.Queue(maxsize = 1)

# CSVファイルを開く
csv_file_2d = open("output_keypoints.csv", mode="w", newline="")
csv_writer_2d = csv.writer(csv_file_2d)
csv_writer_2d.writerow(["frame_id", "kp_name", "kp_index", "x_2d", "y_2d"])

# NPZ生成関数
def create_and_save_npz(keypoints_data, image_width, image_height, fps, output_path):
    """
    メモリ上のキーポイントデータから直接VideoPose3D用の.npzファイルを生成する関数

    Args:
        keypoints_data(kist):フレームごとのキーポイント情報を含むリスト
                             各要素は(frame_id, kp_index, x, y)
        image_width(int):画像の幅
        image_height(int):画像の高さ
        fps(int):fps
        output_path(str):出力する.npzファイルのパス
    """
    if not keypoints_data:
        print("[Caution]There Is No Keypoints Data")
        return
    
    # データからフレーム数とキーポイント数を特定
    max_frame_id = max(item[0] for item in keypoints_data)
    max_kp_index = max(item[1] for item in keypoints_data)
    num_frames = max_frame_id + 1
    num_keypoints = max_kp_index + 1

    # (frames, keypoints, 3)の配列を作成(x, y, confidence)
    keypoints_array = np.zeroes((num_frames, num_keypoints, 3), dtype=np.float32)

    for frame_id, kp_index, x, y, in keypoints_data:
        conf = 1.0 if x != 0.0 and y != 0.0 else 0.0
        keypoints_array[frame_id, kp_index] = [x, y, conf]

    # VideoPose3D用に辞書構造に変換
    positions_2d = {
        'custom_subject':{
            'custom_video':[{
                'keypoints':keypoints_array,
                'video_metadata':{
                    'width': image_width,
                    'height': image_height,
                    'res_w': image_width,
                    'res_h': image_height,
                    'fps': fps,
                }
            }]
        }
    }

    #metadataの作成
    metadata = {
        'layout_name':'coco',
        'num_joints':num_keypoints,
        'keypoints_symmetry':(
            [1, 3, 5, 7, 9, 11, 13, 15], # left
            [2, 4, 6, 8, 10, 12, 14, 16], # right
        )
    }

    # 保存先のディレクトリがなければ作成
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # .npz形式で圧縮保存
    np.savez_compressed(output_path, positions_2d = positions_2d, metadata=metadata)
    print(f"[Success]VideoPose3D用 .npzファイルを保存しました：{output_path}")


# csv_file_3d = open("output_keypoints_3d.csv", mode="w", newline="")
# csv_writer_3d = csv.writer(csv_file_3d)
# header_3d = ["frame_id", "kp_name", "kp_index", "X_3d", "Y_3d", "Z_3d", "estimated_Z_value"]
# csv_writer_3d.writerow(header_3d)
# =================メイン処理 ==================
def main():

    frame_id = 0

    # 2Dキーポイントをメモリに保存するリスト
    all_keypoints_data = []

    pseudo_3d_data = [] # 各フレームで[(x, y, z), (x, y, z),...]
    
    #FPS計算のための変数
    WARMUP_FRAME = 10
    frame_count = 0
    total_time = 0
    start_measurement = False

    model = pose_estimate.load_model(config.MODEL_PATH)

    cap, image = camera_handler.initialize_camera()

    trajectory = []
    time.sleep(1)  # 少し待機してから画像を取得
    
    threading.Thread(target = camera_handler.camere_thread_func, args = (cap, image, frame_queue), daemon = True).start()
    
    print("Starting main loop")
    while True:
        start_time = time.time()
        frame = None

        try:
            frame = frame_queue.get(timeout=1) # 待機して取得
        except queue.Empty:
            print("Frame queue timeout.")
            continue

        if config.camera_matrix is None or config.dist_coeffs is None:
            print("キャリブレーションデータが未定義のため、処理を終了します")
            break
    
        imgsz = 640
        results = model(frame, imgsz, verbose=False)
  
        frame_pose = frame.copy()
        img_h, img_w = frame_pose.shape[:2]

        # 関節インデックス
        current_frame_3d_data = [None] * len(config.KP_NAMES)

        for result in results:
            if result.keypoints is None:
                continue

            kpts = result.keypoints.xy[0].cpu().numpy()  # CPUに戻して処理
            
            # リストにデータを追加
            for kp_idx in range(len(config.KP_NAMES)):
                kp_name = config.KP_NAMES.get(kp_idx, f"kp_{kp_idx}")
                if kp_idx < len(kpts) and not np.all(kpts[kp_idx] == 0):
                    coords_2d = kpts[kp_idx]
                    all_keypoints_data.append((frame_id, kp_idx, coords_2d[0], coords_2d[1]))
                else:
                    # 検出されなかったキーポイントもNaNの代わりに0.0として追加
                    all_keypoints_data.append((frame_id, kp_idx, 0.0, 0.0))

            current_joints_2d_map_indexed = {}
            for i in range(len(config.KP_NAMES)):
                if i < len(kpts):
                    if np.all(kpts[i] == 0):
                        current_joints_2d_map_indexed[i] = None
                    else:
                        current_joints_2d_map_indexed[i] = kpts[i]
                else:
                    current_joints_2d_map_indexed[i] = None

            # 2Dキーポイント保存
            for kp_idx, coords_2d in current_joints_2d_map_indexed.items():
                kp_name = config.KP_NAMES.get(kp_idx, f"kp_{kp_idx}")
                if coords_2d is not None:
                    csv_writer_2d.writerow([frame_id, kp_name, kp_idx, coords_2d[0], coords_2d[1]])
                else:
                    csv_writer_2d.writerow([frame_id, kp_name, kp_idx, "NaN", "Nan"])

            # #全関節の3D座標を推定
            # estimated_3d_coords_map, final_Z_values_map = pose_estimate.get_all_joints_3d_coordinates(
            #     current_joints_2d_map_indexed,
            #     config.body_bones,
            #     config.bone_real_lengths,
            #     config.camera_matrix,
            #     config.KP_NAMES
            # )

            # # 結果をpseudo_3d_dataおよびCSVに保存
            # frame_all_joints_3d = []
            # for kp_idx in range(len(config.KP_NAMES)):
            #     coord_3d = estimated_3d_coords_map.get(kp_idx)
            #     z_value = final_Z_values_map.get(kp_idx, 1e7)
            #     kp_name = config.KP_NAMES.get(kp_idx, f"kp_{kp_idx}")

            #     if coord_3d is not None:
            #         frame_all_joints_3d.append(coord_3d)
            #         csv_writer_3d.writerow([
            #             frame_id, kp_name, kp_idx,
            #             coord_3d[0], coord_3d[1], coord_3d[2], z_value
            #         ])
            #     else:
            #         frame_all_joints_3d.append(np.array([np.nan, np.nan, np.nan]))
            #         csv_writer_3d.writerow([
            #             frame_id, kp_name, kp_idx,
            #             "NaN", "NaN", "NaN", z_value if z_value < 1e7-1 else "Error"
            #         ])
            
            # current_frame_3d_data = frame_all_joints_3d

            # 描画処理
            kpts_for_draw = {}
            for name, idx in config.__dict__.items():
                if name.endswith("_INDEX"):
                    kp_name_str = name.replace("_INDEX", "").lower()
                    if idx in current_joints_2d_map_indexed and current_joints_2d_map_indexed[idx] is not None:
                        coords_np = current_joints_2d_map_indexed[idx]
                        if isinstance(coords_np, np.ndarray):
                            kpts_for_draw[kp_name_str] = coords_np.astype(int)
                        else:
                            kpts_for_draw[kp_name_str] = np.array(coords_np, dtype=int)

            # 骨格の描画 (例)
            # 左腕
            if "left_shoulder" in kpts_for_draw and "left_elbow" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["left_shoulder"], kpts_for_draw["left_elbow"], config.YELLOW, 2)
            if "left_elbow" in kpts_for_draw and "left_wrist" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["left_elbow"], kpts_for_draw["left_wrist"], config.YELLOW, 2)
            # 右腕
            if "right_shoulder" in kpts_for_draw and "right_elbow" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["right_shoulder"], kpts_for_draw["right_elbow"], config.YELLOW, 2)
            if "right_elbow" in kpts_for_draw and "right_wrist" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["right_elbow"], kpts_for_draw["right_wrist"], config.YELLOW, 2)
            # 左胴
            if "left_shoulder" in kpts_for_draw and "left_hip" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["left_shoulder"], kpts_for_draw["left_hip"], config.YELLOW, 2)
            # 右胴
            if "right_shoulder" in kpts_for_draw and "right_hip" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["right_shoulder"], kpts_for_draw["right_hip"], config.YELLOW, 2)
            # 肩幅
            if "left_shoulder" in kpts_for_draw and "right_shoulder" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["left_shoulder"], kpts_for_draw["left_shoulder"], config.YELLOW, 2)
            if "left_hip" in kpts_for_draw and "right_hip" in kpts_for_draw:
                utils.safe_draw_line(frame_pose, kpts_for_draw["left_hip"], kpts_for_draw["right_hip"], config.YELLOW, 2)

            # 主要な関節名の描画
            indices_to_draw_names = [
                config.LEFT_SHOULDER_INDEX, config.LEFT_ELBOW_INDEX, config.LEFT_WRIST_INDEX,
                config.RIGHT_SHOULDER_INDEX, config.RIGHT_ELBOW_INDEX, config.RIGHT_WRIST_INDEX,
                config.LEFT_HIP_INDEX, config.RIGHT_HIP_INDEX
            ]
            kpts_for_name_drawing = {idx: current_joints_2d_map_indexed.get(idx) for idx in indices_to_draw_names if current_joints_2d_map_indexed.get(idx) is not None}
            
            relevant_kpts_for_drawing_names = np.array([val for val in kpts_for_name_drawing.values() if val is not None])
            if relevant_kpts_for_drawing_names.size > 0 :
                 # draw_joints_with_names の kpts 引数は、(N,2)のnumpy配列を期待していると仮定
                 # また、indices 引数は、その kpts 配列の中のどのインデックスのキーポイントに名前を描画するかを指定する
                 # ちょっとややこしいので、単純にキーポイント毎に名前を描画する関数を用意した方が楽かも
                 for idx, coords in kpts_for_name_drawing.items():
                     if coords is not None:
                         cv2.putText(frame_pose, config.KP_NAMES[idx], 
                                     (int(coords[0])+5, int(coords[1])), 
                                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.GREEN, 1)
                         cv2.circle(frame_pose, (int(coords[0]), int(coords[1])), 3, config.RED, -1)

            # 頭部姿勢推定と軌跡描画 (元のコードから流用)
            nose_2d = current_joints_2d_map_indexed.get(config.NOSE_INDEX)
            left_eye_2d = current_joints_2d_map_indexed.get(config.LEFT_EYE_INDEX)
            right_eye_2d = current_joints_2d_map_indexed.get(config.RIGHT_EYE_INDEX)

            if nose_2d is not None and left_eye_2d is not None and right_eye_2d is not None:
                pitch, yaw = pose_estimate.calculate_head_pose(left_eye_2d, right_eye_2d, nose_2d)
                screen_x, screen_y = pose_estimate.calculate_screen_point(pitch, yaw, config.SCREEN_DISTANCE)

                img_h, img_w = frame_pose.shape[:2]
                traj_x = int((screen_x + 1) * img_w / 2)
                traj_y = int((1 - screen_y) * img_h / 2) # Y軸反転
                trajectory.append((traj_x, traj_y))

                if len(trajectory) > config.TRAIL_LENGTH:
                    trajectory.pop(0)
                
                # 軌跡描画 (元の draw_artistic_trail のようなものがあれば)
                for i in range(1, len(trajectory)):
                    if trajectory[i-1] is None or trajectory[i] is None:
                        continue
                    cv2.line(frame_pose, trajectory[i-1], trajectory[i], config.CYAN, 2)


                cv2.putText(frame_pose, f"Pitch: {pitch:.1f}  Yaw: {yaw:.1f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame_pose, f"Screen: X={screen_x:.2f}m, Y={screen_y:.2f}m", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)


            # 最初の1人処理したらループ抜ける (複数人対応しない場合)
            break 

        # # 1フレーム分の処理が完了 (複数人検出されても、最初の1人のデータのみ current_frame_3d_data に格納)
        # `pseudo_3d_data` はリストのリストではなく、フレーム毎のNumPy配列のリストにする
        # 各要素は (num_joints, 3) の形状を持つ配列
        # if any(d is not None for d in current_frame_3d_data): # 有効な3Dデータがある場合のみ追加
        #      # np.arrayに変換して保存
        #      # pseudo_3d_data.append(np.array(current_frame_3d_data)) # これだと current_frame_3d_data が list of np.array の場合に dtype=object になる
        #      # 各要素がnp.array([x,y,z])またはnp.array([nan,nan,nan])であることを確認
        #      save_data = []
        #      for joint_data in current_frame_3d_data:
        #          if isinstance(joint_data, np.ndarray) and joint_data.shape == (3,):
        #              save_data.append(joint_data)
        #          else: # 予期せぬデータやNoneの場合はnanで埋める
        #              save_data.append(np.array([np.nan, np.nan, np.nan]))
             # pseudo_3d_data.append(np.array(save_data, dtype=np.float32)) # npy保存用リスト

        # # --- 3D座標の表示 (例: 左手首) ---
        # lwrist_idx = config.LEFT_WRIST_INDEX
        # lwrist_3d = estimated_3d_coords_map.get(lwrist_idx) if 'estimated_3d_coords_map' in locals() else None
        # if lwrist_3d is not None:
        #     cv2.putText(frame_pose, 
        #                 f"L_Wrist 3D (mm): X={lwrist_3d[0]:.0f} Y={lwrist_3d[1]:.0f} Z={lwrist_3d[2]:.0f}",
        #                 (20, img_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.MAGENTA, 2)
        # # else:
        # #     cv2.putText(frame_pose_display, "L_Wrist 3D: N/A", (20, img_h - 20), 
        # #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.MAGENTA, 2)

        # cv2.imshow("Pose Estimation with 3D", frame_pose)

        frame_id += 1

        #フレーム処理時間の計算
        frame_time = time.time() - start_time
        if not start_measurement:
            frame_count += 1
            if frame_count >= WARMUP_FRAME:
                print("Warming up complete. Starting FPS measurement.")
                start_measurement = True
                frame_count = 0
                total_time = 0
        else:
            total_time += frame_time
            frame_count += 1

        key = cv2.waitKey(10)
        if key == ord('q'):
            break
        elif key == ord('c'):
            trajectory = []  # トラックを空にする
    #ループ終了後の処理
    print("Main Loop Finish")

    # 画像サイズ
    print(f"screen size: Width = {img_w}, Height = {img_h}")

    #平均FPS
    if frame_count > 0:
        average_fps = frame_count / total_time
        # 平均FPS出力（測定が行われていれば）
        if start_measurement and frame_count > 0 and total_time > 0:
            average_fps = frame_count / total_time
            print(f"Average FPS: {average_fps:.2f}")
        else:
            print("FPS計測が行われませんでした。")
    
    # 蓄積したデータを使ってNPZファイルを生成・保存
    output_npz_path = r'C:\VideoPose3D\data\data_2d_h36m_custom_keypoints.npz'
    create_and_save_npz(all_keypoints_data, img_w. img_h, int(average_fps), output_npz_path)

    # np.save("pseudo_3d_data.npy", np.array(pseudo_3d_data, dtype = np.float32))
    # print("3Dデータをpseudo_3d_data.npyに保存しました")

    csv_file_2d.close()
    # csv_file_3d.close()
    if cap is not None: # capが初期化されていれば
        # camera_handler.stop_camera_thread() # もしそのような関数があれば
        # スレッドがデーモンなので、メインスレッド終了時に自動終了するが、
        # リソース解放は明示的に行うのが望ましい
        if hasattr(cap, 'stop_acquisition') and callable(getattr(cap, 'stop_acquisition')):
            cap.stop_acquisition()
        if hasattr(cap, 'close_device') and callable(getattr(cap, 'close_device')):
            cap.close_device()
        print("Camera resources released.")
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()

    