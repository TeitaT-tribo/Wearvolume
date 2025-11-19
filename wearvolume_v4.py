'''
このスクリプトは pandas, opencv-python (cv2), matplotlib, numpy を必要とします。
本スクリプトの実行前に上記のライブラリをインストールしてください．
'''

# v4: フィッティングを1回のみに変更

import os
import sys  # エラー出力(stderr)のために追加
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import numpy as np
import re  # CSVの単位除去のために追加
from scipy.interpolate import griddata #

# =============================================================================
# wearvolume_v2_00_convert_csv_values.py より
# =============================================================================

def convert_csv_values(input_filepath):
    """
    CSVファイルの1行目と1列目にある「数値[単位]」形式のセルを数値のみに変換する関数。

    Args:
        input_filepath (str): 入力CSVファイルのパス。
    """
    # --- 1. ファイルの存在確認 ---
    if not os.path.exists(input_filepath):
        print(f"エラー: ファイルが見つかりません。パスを確認してください: {input_filepath}")
        return

    # --- 2. 出力ファイル名の生成 ---
    # ファイル名を拡張子とそれ以外に分割
    base, ext = os.path.splitext(input_filepath)
    output_filepath = f"{base}_df{ext}"

    try:
        # --- 3. CSVファイルの読み込み ---
        # ヘッダーやインデックスとして解釈させないために header=None, index_col=None を指定
        df = pd.read_csv(input_filepath, header=None, index_col=None, encoding='utf-8', dtype=str)
        
        # --- 4. 変換処理 ---
        # 正規表現パターン: 「(数値)[任意の単位]」を検出する
        # ^(-?\d+\.?\d*) : 行頭の、マイナスを含む可能性のある整数または小数をキャプチャ
        # \s* : 数値と単位の間の任意個の空白（念のため）
        # \[.*\]$           : 角括弧で囲まれ、行末まで続く単位部分
        pattern = re.compile(r'^(-?\d+\.?\d*)\s*\[.*\]$')
        
        # 1行目（ヘッダー行）の処理 (1列目を除く)
        for j in range(1, df.shape[1]):
            cell_value = df.iloc[0, j]
            # セルが空でない場合のみ処理
            if pd.notna(cell_value) and cell_value.strip() != '':
                match = pattern.match(str(cell_value))
                if match:
                    # パターンに一致した場合、キャプチャした数値部分（グループ1）で置き換える
                    df.iloc[0, j] = match.group(1)
                else:
                    # パターンに一致しない場合、警告を表示
                    print(f"警告: 1行目, {j+1}列目のセル \"{cell_value}\" は '数値[単位]' の形式ではありません。")

        # 1列目の処理 (1行目を除く)
        for i in range(1, df.shape[0]):
            cell_value = df.iloc[i, 0]
            # セルが空でない場合のみ処理
            if pd.notna(cell_value) and cell_value.strip() != '':
                match = pattern.match(str(cell_value))
                if match:
                    # パターンに一致した場合、数値部分で置き換える
                    df.iloc[i, 0] = match.group(1)
                else:
                    # パターンに一致しない場合、警告を表示
                    print(f"警告: {i+1}行目, 1列目のセル \"{cell_value}\" は '数値[単位]' の形式ではありません。")

        # --- 5. 変換後のCSVファイルを保存 ---
        # header=False, index=False で余分なヘッダーやインデックスが出力されるのを防ぐ
        df.to_csv(output_filepath, header=False, index=False, encoding='utf-8')
        
        print(f"変換が完了しました。出力ファイル: {output_filepath}")

    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりません: {input_filepath}")
    except Exception as e:
        print(f"予期せぬエラーが発生しました: {e}")

# =============================================================================
# wearvolume_v2_01_matrix2array.py より
# =============================================================================

def convert_matrix_csv_to_point_cloud_robust(file_path: str) -> np.ndarray | None:
    """
    マトリクス形式のCSVをN行3列の点群データ(np.ndarray)に変換する（高堅牢性版）。

    指定された要件に従い、入力データの検証とエラーハンドリングを強化しています。

    Args:
        file_path (str): 入力CSVファイルのパス。

    Returns:
        np.ndarray | None: 変換に成功した場合はN行3列のNumPy配列。
                           処理が中断された場合はNoneを返す。
    """
    # 1. ファイルが存在しない場合のエラーハンドリング
    if not os.path.exists(file_path):
        print(f"FileNotFoundError: 指定されたファイル '{file_path}' が見つかりません。")
        return None

    try:
        # 2. CSVの形式が不正な場合（非数値セル）のチェック
        # まずは全てのセルを文字列として読み込む
        df_raw = pd.read_csv(file_path, header=None, dtype=str)
        
        non_numeric_cells = []
        # 全てのセルをチェック
        for r_idx, row in df_raw.iterrows():
            for c_idx, cell in row.items():
                # 空欄（None, NaN, または空文字列）でないセルのみを対象
                if pd.notna(cell) and str(cell).strip() != '':
                    try:
                        float(cell)
                    except ValueError:
                        # floatに変換できない場合、その位置を記録
                        non_numeric_cells.append(f"[行:{r_idx + 1}, 列:{c_idx + 1}]")
        
        # 非数値セルが一つでも見つかった場合、全て表示して処理を中断
        if non_numeric_cells:
            print("エラー: CSVファイルに数値に変換できないセルが含まれています。")
            for cell_pos in non_numeric_cells:
                print(cell_pos)
            return None

        # 3. 座標の欠損をチェックしつつ、データを行/列を無視して処理
        # 全て数値に変換可能であることが確認できたので、改めて読み込む
        df = pd.read_csv(file_path, header=0, index_col=0)

        # y座標（列名）の検証
        original_cols = df.columns
        # errors='coerce'で数値変換できないものはNaNになる
        numeric_cols = pd.to_numeric(original_cols, errors='coerce')
        valid_cols_mask = pd.notna(numeric_cols)
        
        # 欠損しているy座標のインデックスを表示
        for i, is_valid in enumerate(valid_cols_mask):
            if not is_valid:
                # 列番号は1から始まるため +2 (+1 for 0-index, +1 for index col)
                print(f"座標の欠損: 列 {i + 2} のy座標 ('{original_cols[i]}') を無視します。")
        
        # x座標（行名）の検証
        original_rows = df.index
        numeric_rows = pd.to_numeric(original_rows, errors='coerce')
        valid_rows_mask = pd.notna(numeric_rows)

        # 欠損しているx座標のインデックスを表示
        for i, is_valid in enumerate(valid_rows_mask):
            if not is_valid:
                # 行番号は1から始まるため +2 (+1 for 0-index, +1 for header row)
                print(f"座標の欠損: 行 {i + 2} のx座標 ('{original_rows[i]}') を無視します。")

        # 4. 有効なデータのみを抽出して変換
        # 有効な行と列のみを選択
        df_valid = df.loc[valid_rows_mask, valid_cols_mask]
        # 座標も数値型に変換
        df_valid.index = numeric_rows[valid_rows_mask]
        df_valid.columns = numeric_cols[valid_cols_mask]

        # 空欄セルを無視してN行3列形式に変換
        point_cloud_series = df_valid.stack()
        point_cloud_df = point_cloud_series.reset_index()
        
        # reset_index() の結果、列は [index(y), column(x), value(D)] の順になる
        point_cloud_df.columns = ['y', 'x', 'D']
        
        # 最終的な出力を [x, y, D] の順序に並べ替える
        point_cloud_df = point_cloud_df[['x', 'y', 'D']]
        
        point_cloud = point_cloud_df.to_numpy()
        
        return point_cloud

    except Exception as e:
        print(f"予期せぬエラーが発生しました: {e}")
        return None

# =============================================================================
# wearvolume_v2_02_get_non_wear_point_cloud.py より
# =============================================================================

def get_non_wear_point_cloud(
    all_point_cloud: np.ndarray,
    px_center_x: int,
    px_center_y: int,
    px_diameter: int,
    microns_per_pixel_x: float,
    microns_per_pixel_y: float,
    physical_origin_x: float = 0.0,
    physical_origin_y: float = 0.0
) -> tuple:
    """
    点群データから円形の摩耗痕領域(W)を取り除く関数。

    ピクセル座標で指定された領域を物理座標に変換し、
    その円の内部に含まれる点群を除外します。

    Args:
        all_point_cloud (np.ndarray): N行3列の点群データ [x, y, z] (単位: μm)。
        px_center_x (int): 摩耗痕中心のxピクセル座標 (原点: 左上)。
        px_center_y (int): 摩耗痕中心のyピクセル座標 (原点: 左上)。
        px_diameter (int): 摩耗痕の直径 (ピクセル数)。
        microns_per_pixel_x (float): X方向のスケール (1ピクセルあたりのμm)。
        microns_per_pixel_y (float): Y方向のスケール (1ピクセルあたりのμm)。
        physical_origin_x (float): ピクセル(0,0)に対応する物理X座標 (μm)。
        physical_origin_y (float): ピクセル(0,0)に対応する物理Y座標 (μm)。

    Returns:
        tuple: (non_wear_point_cloud, wear_point_cloud, wear_center_physical, wear_radius_physical)
            - non_wear_point_cloud (np.ndarray): 摩耗痕領域"外"の点群データ。
            - wear_point_cloud (np.ndarray): 摩耗痕領域"内"の点群データ。
            - wear_center_physical (np.ndarray): 摩耗痕中心の物理座標 [x, y] (μm)。
            - wear_radius_physical (float): 摩耗痕の半径 (μm)。
    """

    # --- STEP 1: ピクセル座標を物理座標に変換 ---
    # 中心の物理座標を計算
    wear_center_physical_x = (px_center_x * microns_per_pixel_x) + physical_origin_x
    wear_center_physical_y = (px_center_y * microns_per_pixel_y) + physical_origin_y
    wear_center_physical = np.array([wear_center_physical_x, wear_center_physical_y])

    # 半径の物理的な長さを計算 (X方向とY方向の平均スケールを使用)
    avg_microns_per_pixel = (microns_per_pixel_x + microns_per_pixel_y) / 2.0
    wear_radius_physical = (px_diameter / 2.0) * avg_microns_per_pixel

    # --- STEP 2: 各点と摩耗痕中心との距離を計算 ---
    # all_point_cloudからx, y座標のみを抽出
    points_xy = all_point_cloud[:, :2]

    # NumPyのブロードキャスティングを使い、全点からの距離を一度に計算
    distances = np.linalg.norm(points_xy - wear_center_physical, axis=1)

    # --- STEP 3: 距離に基づいて点群をフィルタリング ---
    # 摩耗痕領域"外"の点のインデックス（ブールマスク）を作成
    is_non_wear = distances > wear_radius_physical

    # ブールマスクを使って摩耗痕領域内外の点群を効率的に分割
    non_wear_point_cloud = all_point_cloud[is_non_wear]
    wear_point_cloud = all_point_cloud[~is_non_wear] # `~`はブール値の反転

    print(f"摩耗痕の中心(物理座標): ({wear_center_physical_x:.2f}, {wear_center_physical_y:.2f}) μm")
    print(f"摩耗痕の直径(物理座標): {2*wear_radius_physical:.2f} μm")
    print(f"全{len(all_point_cloud)}点のうち、摩耗領域外: {len(non_wear_point_cloud)}点, 摩耗領域内: {len(wear_point_cloud)}点")

    return non_wear_point_cloud, wear_point_cloud, wear_center_physical, wear_radius_physical

# =============================================================================
# xtract_real_wear_points.py より
# =============================================================================

def extract_real_wear_points(wear_point_cloud, sphere_center, sphere_diameter):
    """
    点群(wear_point_cloud)から、指定された球の下面(上面)よりも
    Z座標が小さい点群(real_wear_point_cloud)を抽出します。
    ※ 元のコードに基づき、球の「上面」 (zc + sqrt(...)) を基準にしています。

    条件:
    z < zc + sqrt(R^2 - (x - xc)^2 - (y - yc)^2)

    Args:
        wear_point_cloud (np.ndarray): N行3列の点群データ (x, y, z)
        sphere_center (list or tuple or np.ndarray): 球の中心 [xc, yc, zc]
        sphere_diameter (float): 球の直径 (R = sphere_diameter / 2)

    Returns:
        np.ndarray: 条件を満たす点のみを抽出した点群
    """
    
    # 1. パラメータと座標を展開
    x = wear_point_cloud[:, 0]
    y = wear_point_cloud[:, 1]
    z = wear_point_cloud[:, 2]
    
    # 中心座標をndarrayに変換（リストやタプルでも対応可）
    xc, yc, zc = np.asarray(sphere_center)
    
    R = sphere_diameter / 2.0
    R_squared = R**2
    
    # 2. 条件式の計算
    
    # (x - xc)^2 + (y - yc)^2
    dist_xy_squared = (x - xc)**2 + (y - yc)**2
    
    # sqrtの中身 (R^2 - dist_xy_squared)
    sqrt_arg = R_squared - dist_xy_squared
    
    # sqrt_arg が負（点が球のXY射影の外側）の場合、np.sqrt は nan を返し、
    # 'invalid value' 警告が出ます。
    # np.errstateでこの警告を一時的に無視します。
    with np.errstate(invalid='ignore'):
        # zc + sqrt(...) (球の上面のZ座標)
        # (sqrt_arg < 0 の場合、ここは nan になります)
        sphere_z_surface = zc + np.sqrt(sqrt_arg)
    
    # 3. マスクの作成
    # z < sphere_z_surface
    # (z < nan は False として扱われるため、射影の外側の点は除外されます)
    mask = z < sphere_z_surface
        
    # 4. マスクを使って点群を抽出
    real_wear_point_cloud = wear_point_cloud[mask]
    unextracted_wear_point_cloud = wear_point_cloud[~mask]
    print(f"全点群 {len( wear_point_cloud)}点のうち、")
    print(f"計算対象の点群数: {len(real_wear_point_cloud)}点, 計算対象外の点群数: {len(unextracted_wear_point_cloud)}点")
    
    return real_wear_point_cloud, unextracted_wear_point_cloud

# =============================================================================
# calculate_total_wear_volume.py より
# =============================================================================

def calculate_total_wear_volume(real_wear_point_cloud, 
                                sphere_center, 
                                sphere_diameter, 
                                microns_unit_area):
    """
    摩耗点群の各点について、球の上面からの垂直距離(w)を計算し、
    その総和に単位面積あたりの係数を乗じた値を計算します。
    
    計算式:
    w(x,y) = (zc + sqrt(R^2 - (x - xc)^2 - (y - yc)^2)) - z
    Total_W = sum(w)
    Result = Total_W * microns_unit_area

    Args:
        real_wear_point_cloud (np.ndarray): N行3列の摩耗点群 (x, y, z)
        sphere_center (list or np.ndarray): 球の中心 [xc, yc, zc]
        sphere_diameter (float): 球の直径
        microns_unit_area (float): 面積あたりのスケーリング係数

    Returns:
        float: 計算結果
    """
    
    # 0. 点群が空の場合は 0 を返す
    if real_wear_point_cloud.shape[0] == 0:
        print("point cloud is not exist")
        return 0.0

    # 1. パラメータと座標を展開
    x = real_wear_point_cloud[:, 0]
    y = real_wear_point_cloud[:, 1]
    z = real_wear_point_cloud[:, 2]
    
    xc, yc, zc = np.asarray(sphere_center)
    
    R = sphere_diameter / 2.0
    R_squared = R**2
    
    # 2. w(x,y) の計算
    
    # (x - xc)^2 + (y - yc)^2
    dist_xy_squared = (x - xc)**2 + (y - yc)**2

    # sqrtの中身 (R^2 - dist_xy_squared)
    # real_wear_point_cloud はextract_real_wear_points関数でフィルタリングされている前提のため、
    # この中身が負になることはない（＝球のXY射影の内側にある）と仮定します。
    sqrt_arg = R_squared - dist_xy_squared
    
    # 負の値がある場合、警告を無視しつつnanにする
    with np.errstate(invalid='ignore'):
        sqrt_val = np.sqrt(sqrt_arg)
        
    # もし nan が発生した場合（フィルタリングが不完全だった場合）に備え、
    # nan になる点は計算から除外する (w_valuesがnanになるため)
    valid_mask = ~np.isnan(sqrt_val)
    if not np.all(valid_mask):
        print("警告: 摩耗領域内に球のXY射影外の点が含まれていました。これらは除外されます。")
        x = x[valid_mask]
        y = y[valid_mask]
        z = z[valid_mask]
        sqrt_val = sqrt_val[valid_mask]

    # zc + sqrt(...)  (球の上面のz座標)
    sphere_z_surface = zc + sqrt_val
    
    # w = (球の上面z) - (実際のz)
    w_values = sphere_z_surface - z
    
    # 3. 全てのwを足し合わせる
    total_w = np.sum(w_values)
    
    # 4. 係数を掛けて最終結果を返す
    result = total_w * microns_unit_area
    
    return result

# =============================================================================
# fitting.py より
# =============================================================================

def sphere_fit(point_cloud):
    """
    入力
        point_cloud: 点群のxyz座標のリスト(Nx3 numpy array)

    出力
        radius : 近似球の半径 スカラー
        sphere_center : 球の中心座標 xyz numpyのarray
    """

    A_1 = np.zeros((3,3))
    #Aのカッコの中の１項目用に変数A_1をおく
    v_1 = np.array([0.0,0.0,0.0])
    v_2 = 0.0
    v_3 = np.array([0.0,0.0,0.0])
    #ベクトルの１乗、２乗、３乗平均の変数をv_1, v_2, v_3とする
    #１乗、３乗はベクトル、２乗はスカラーとなる

    N = len(point_cloud)
    #Nは点群の数
    
    if N == 0:
        print("エラー: sphere_fit に空の点群が渡されました。")
        return 0.0, np.array([0.0, 0.0, 0.0])

    """シグマの計算"""
    for v in point_cloud:
        v_1 += v
        v_2 += np.dot(v, v)
        v_3 += np.dot(v, v) * v

        A_1 += np.dot(np.array([v]).T, np.array([v]))

    v_1 /= N
    v_2 /= N
    v_3 /= N
    A = 2 * (A_1 / N - np.dot(np.array([v_1]).T, np.array([v_1])))
    # 式②
    b = v_3 - v_2 * v_1
    # 式③
    
    try:
        sphere_center = np.dot(np.linalg.inv(A), b)
    except np.linalg.LinAlgError:
        print("エラー: 球面フィッティングで特異行列が発生しました。中心を(0,0,0)とします。")
        sphere_center = np.array([0.0, 0.0, 0.0])
        
    #　式①
    radius = (sum(np.linalg.norm(np.array(point_cloud) - sphere_center, axis=1))
              /len(point_cloud))

    return(radius, sphere_center)

# =============================================================================
# wearvolume_v2_test.py より (Helper Functions)
# =============================================================================

def add_suffix_to_filename(filepath, suffix="_value"):
  """
  ファイルパスの拡張子の直前に、指定された接尾辞(suffix)を追加します。

  Args:
    filepath (str): 元のファイルパス
    suffix (str, optional): 追加したい文字列。デフォルトは "_value"。

  Returns:
    str: 接尾辞が追加された新しいファイルパス
  """
  # 1. ファイルパスを「拡張子より前の部分(root)」と「拡張子(ext)」に分割
  # 例: "path/to/file.csv" -> ("path/to/file", ".csv")
  root, ext = os.path.splitext(filepath)
  
  # 2. root に suffix を追加し、その後ろに ext を結合
  new_filepath = root + suffix + ext
  
  return new_filepath

def change_file_ext_csv_to_img(filepath, new_ext="jpg"):
  """
  csvファイルパスの拡張子（ext）を画像ファイルのやつに変更

  Args:
    filepath (str): 元のファイルパス
    ext (str, optional): 変更したい拡張子。デフォルトは "jpg"。

  Returns:
    str: 拡張子が変更された新しいファイルパス
  """
  # 1. ファイルパスを「拡張子より前の部分(root)」と「拡張子(ext)」に分割
  # 例: "path/to/file.csv" -> ("path/to/file", ".csv")
  root, ext = os.path.splitext(filepath)
  
  # 2. root に new_ext を結合
  new_filepath = root + "." + new_ext

  return new_filepath

def get_csv_maxes_and_indices_pandas(filepath, encoding='utf-8'):
    """
    pandasを使ってCSVファイルの1列目と1行目の最大値とインデックスを取得します。
    """
    try:
        df = pd.read_csv(filepath, header=None, encoding=encoding)
        
        # 1列目 (iloc[:, 0]) を数値に変換
        col1_series = pd.to_numeric(df.iloc[:, 0], errors='coerce')
        # 1行目 (iloc[0, :]) を数値に変換
        row1_series = pd.to_numeric(df.iloc[0, :], errors='coerce')
        
        # --- 1列目の処理 ---
        if col1_series.isnull().all():
            # すべて数値でない場合
            max_col1_val, max_col1_idx = None, None
        else:
            # .max()で最大値、.idxmax()でそのインデックス(行番号)を取得
            max_col1_val = col1_series.max()
            max_col1_idx = col1_series.idxmax() # 0始まりの行index
            
        # --- 1行目の処理 ---
        if row1_series.isnull().all():
            max_row1_val, max_row1_idx = None, None
        else:
            max_row1_val = row1_series.max()
            max_row1_idx = row1_series.idxmax() # 0始まりの列index

        # .idxmax() は int64 型で返すことがあるため、標準の int に変換（任意）
        if max_col1_idx is not None: max_col1_idx = int(max_col1_idx)
        if max_row1_idx is not None: max_row1_idx = int(max_row1_idx)

        return ((max_row1_val, max_row1_idx), (max_col1_val, max_col1_idx))
        
    except pd.errors.EmptyDataError:
        print("ファイルが空です。")
        return ((None, None), (None, None))
    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりません。 {filepath}", file=sys.stderr)
        return ((None, None), (None, None))
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        return ((None, None), (None, None))
    

def visualize_point_cloud(image_size_physical_x, image_size_physical_y, center_phys, radius_phys, img_filepath, unextracted_wear_point_cloud):
    '''
    摩耗痕の中心座標および半径から摩耗痕の範囲を表示する関数．
    '''
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.xlim(0, image_size_physical_x)
    # plt.ylim(0, image_size_physical_y) #点群plotのY方向を逆転させる修正でコメントアウト

    # 摩耗領域"外"の点群をプロット (青)
    # ax.scatter(non_wear_data[:, 0], non_wear_data[:, 1], s=5, c='blue', label='Non-Wear Area')
    # 計算対象外の点群をプロット（赤）
    if unextracted_wear_point_cloud.shape[0] > 0:
        ax.scatter(unextracted_wear_point_cloud[:, 0], unextracted_wear_point_cloud[:, 1], s=1, c='red', label='Unvalid data plot')

    # 摩耗痕の円を描画
    wear_circle = plt.Circle(center_phys, radius_phys, color='red', fill=False, linestyle='--', label='Wear Boundary')
    ax.add_artist(wear_circle)
    ax.set_title('Point Cloud Filtering Result')
    ax.set_xlabel('Physical X (μm)')
    ax.set_ylabel('Physical Y (μm)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend()

    # 画像を読み込む。
    if os.path.exists(img_filepath):
        bgr_image = cv2.imread(img_filepath)
        # BGRのデータの並びからRGBのデータの並びに変換
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        
        # 枠内に収まるよう画像をリサイズして表示する。
        # extent=[left, right, bottom, top]
        # Y軸を反転させるため、bottom=Y_max, top=0 とします
        plt.imshow(rgb_image, extent=[0, image_size_physical_x, image_size_physical_y, 0], alpha=0.5)
    else:
        print(f"警告: 画像ファイルが見つかりません: {img_filepath}。グラフに画像は表示されません。")


    plt.show()

# =============================================================================
# wearvolume_v2_test.py より (Helper Functions)
# =============================================================================

def visualize_cross_sections(all_point_cloud, sphere_center, sphere_radius):
    """
    球の中心に最も近いグリッド点を通るXZ平面・YZ平面に平行な断面について、
    点群と球の断面を可視化する関数。

    Args:
        all_point_cloud (np.ndarray): 全点群 (N, 3)
        sphere_center (np.ndarray): 球の中心 [xc, yc, zc]
        sphere_radius (float): 球の半径 R
    """
    
    print("\n--- Cross-section Visualization ---")
    
    # --- 1. パラメータの展開 ---
    xc, yc, zc = sphere_center
    R = sphere_radius
    
    # --- 2. grid_sphere_center の特定 (XY平面の距離で最近傍) ---
    
    # all_point_cloud が空でないかチェック
    if all_point_cloud.shape[0] == 0:
        print("エラー: all_point_cloud が空です。断面表示をスキップします。")
        return

    # all_point_cloud の X, Y 座標のみ (N, 2) を抽出
    all_point_cloud_xy = all_point_cloud[:, :2] 
    
    # sphere_center の X, Y 座標のみ (2,) を抽出
    sphere_center_xy = sphere_center[:2]
    
    # XY平面上での距離 (Euclid距離) を計算
    # (all_point_cloud_xy - sphere_center_xy) は (N, 2) の配列
    # np.linalg.norm(..., axis=1) で各点の距離(N,)を計算
    distances_2d = np.linalg.norm(all_point_cloud_xy - sphere_center_xy, axis=1)
    
    # 最も距離が近い点のインデックス（配列内の位置）を取得
    closest_index = np.argmin(distances_2d)
    
    # そのインデックスに対応する元の all_point_cloud 上の点 (3D座標) を grid_sphere_center とする
    grid_sphere_center = all_point_cloud[closest_index]
    
    # --- 3. 平面1 (x=const) と 平面2 (y=const) の定義 ---
    # grid_sphere_center を通る平面
    plane1_x = grid_sphere_center[0]
    plane2_y = grid_sphere_center[1]
    
    print(f"球の中心 (理論値): ({xc:.2f}, {yc:.2f}, {zc:.2f})")
    print(f"最近傍グリッド点 (grid_sphere_center): ({grid_sphere_center[0]:.2f}, {grid_sphere_center[1]:.2f}, {grid_sphere_center[2]:.2f})")
    print(f"平面1 (YZ平面に平行) の X座標: {plane1_x:.2f}")
    print(f"平面2 (XZ平面に平行) の Y座標: {plane2_y:.2f}")

    # --- 4. 平面上の点群データを抽出 ---
    # 浮動小数点数の比較のため、np.isclose を使用
    points_on_plane1 = all_point_cloud[np.isclose(all_point_cloud[:, 0], plane1_x)]
    points_on_plane2 = all_point_cloud[np.isclose(all_point_cloud[:, 1], plane2_y)]
    
    if points_on_plane1.shape[0] == 0:
        print(f"警告: 平面1 (X={plane1_x:.2f}) 上に点群が見つかりません。")
    if points_on_plane2.shape[0] == 0:
        print(f"警告: 平面2 (Y={plane2_y:.2f}) 上に点群が見つかりません。")

    # --- 5. 球の断面（円弧）を計算 ---
    
    # 平面1 (x = plane1_x) との断面 (YZ平面上の円)
    # 球の方程式: (x-xc)^2 + (y-yc)^2 + (z-zc)^2 = R^2
    # -> (y-yc)^2 + (z-zc)^2 = R^2 - (plane1_x - xc)^2
    R1_sq = R**2 - (plane1_x - xc)**2
    arc1_y, arc1_z = None, None
    if R1_sq > 0:
        R1 = np.sqrt(R1_sq) # 断面円の半径
        theta = np.linspace(0, 2 * np.pi, 30000)
        arc1_y = yc + R1 * np.cos(theta) # 断面円の中心は (yc, zc)
        arc1_z = zc + R1 * np.sin(theta)
    
    # 平面2 (y = plane2_y) との断面 (XZ平面上の円)
    # -> (x-xc)^2 + (z-zc)^2 = R^2 - (plane2_y - yc)^2
    R2_sq = R**2 - (plane2_y - yc)**2
    arc2_x, arc2_z = None, None
    if R2_sq > 0:
        R2 = np.sqrt(R2_sq) # 断面円の半径
        theta = np.linspace(0, 2 * np.pi, 30000)
        arc2_x = xc + R2 * np.cos(theta) # 断面円の中心は (xc, zc)
        arc2_z = zc + R2 * np.sin(theta)

    # --- 6. グラフの描画 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # グラフ1: 平面1 (YZ断面)
    ax1.set_title(f'Cross-section at X = {plane1_x:.2f} μm (Y-Z Plane)')
    ax1.set_xlabel('Physical Y (μm)')
    ax1.set_ylabel('Physical Z (μm)')
    if points_on_plane1.shape[0] > 0:
        # X座標がplane1_xである点の (Y, Z) をプロット
        ax1.scatter(points_on_plane1[:, 1], points_on_plane1[:, 2], s=5, label='Points on Plane 1')
    if arc1_y is not None:
        ax1.plot(arc1_y, arc1_z, 'r--', label='Sphere Cross-section')
    ax1.set_aspect('equal', adjustable='box')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend()
    
    # グラフ2: 平面2 (XZ断面)
    ax2.set_title(f'Cross-section at Y = {plane2_y:.2f} μm (X-Z Plane)')
    ax2.set_xlabel('Physical X (μm)')
    ax2.set_ylabel('Physical Z (μm)')
    if points_on_plane2.shape[0] > 0:
        # Y座標がplane2_yである点の (X, Z) をプロット
        ax2.scatter(points_on_plane2[:, 0], points_on_plane2[:, 2], s=5, label='Points on Plane 2')
    if arc2_x is not None:
        ax2.plot(arc2_x, arc2_z, 'r--', label='Sphere Cross-section')
    ax2.set_aspect('equal', adjustable='box')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

# =============================================================================
# wearvolume_v2_test.py より (Main execution)
# =============================================================================

# LMeyeからエクスポートしたてほやほやのcsvファイルパス
csv_filepath = r"c:\Users\theta\Documents\research\arbeit\20251015_wearvolume\EXP137\EXP137_Ball_x20_median33-1.csv"

# ImageJで取得した摩耗痕中心座標 (X, Y) と直径（Feret）
wear_center_x = 509
wear_center_y = 541
wear_diameter = 894


if __name__ == '__main__':
    # img_filepath = change_file_ext_csv_to_img(csv_filepath)
    img_filepath = r"c:\Users\theta\Documents\research\arbeit\20251015_wearvolume\EXP137\EXP137_Ball_x20.bmp"
    
    # --- 1. CSVの単位を除去 ---
    convert_csv_values(csv_filepath)
    csv_filepath = add_suffix_to_filename(csv_filepath, "_df") # "_df.csv" のパスに変更
    
    # --- 2. CSVを点群(Nx3)に変換 ---
    all_point_cloud = convert_matrix_csv_to_point_cloud_robust(csv_filepath)
    
    if all_point_cloud is None:
        print("エラー: 点群の読み込みに失敗しました。処理を終了します。")
        sys.exit()

    # --- 3. 座標系の設定 ---
    # csvファイルのmatrixサイズを取得し，画像サイズとする．
    (image_size_physical_x, image_size_pixel_x), (image_size_physical_y, image_size_pixel_y) = get_csv_maxes_and_indices_pandas(csv_filepath)
    
    if image_size_pixel_x is None or image_size_pixel_y is None:
         print("エラー: CSVからピクセルサイズを取得できませんでした。処理を終了します。")
         sys.exit()

    print(f"pixel size: {int(image_size_pixel_x)} px * {int(image_size_pixel_y)} px")
    print(f"physical size: {image_size_physical_x:.2f} um * {image_size_physical_y:.2f} um")

    # 座標変換
    MICRONS_PER_PIXEL_X = image_size_physical_x / image_size_pixel_x
    MICRONS_PER_PIXEL_Y = image_size_physical_y / image_size_pixel_y
    PHYSICAL_ORIGIN_X = 0   # 画像の左端は、物理座標の0μmから始まると仮定
    PHYSICAL_ORIGIN_Y = 0   # 画像の上端は、物理座標の0μmから始まると仮定

    # --- ユーザーが指定する摩耗痕の情報 (ピクセル単位) ---
    PX_CENTER_X = wear_center_x # ピクセル
    PX_CENTER_Y = wear_center_y # ピクセル
    PX_DIAMETER = wear_diameter # ピクセル

    # --- 4. 1回目の球面フィッティング (ユーザー指定のピクセル座標基準) ---
    print("\n--- 1st Fitting (User Pixel Coords) ---")
    non_wear_data, wear_data, center_phys, radius_phys = get_non_wear_point_cloud(
        all_point_cloud=all_point_cloud,
        px_center_x=PX_CENTER_X,
        px_center_y=PX_CENTER_Y,
        px_diameter=PX_DIAMETER,
        microns_per_pixel_x=MICRONS_PER_PIXEL_X,
        microns_per_pixel_y=MICRONS_PER_PIXEL_Y,
        physical_origin_x=PHYSICAL_ORIGIN_X,
        physical_origin_y=PHYSICAL_ORIGIN_Y
    )

    print("摩耗痕中心座標を計算中")
    sphere_radius_1, sphere_center_1 = sphere_fit(non_wear_data)
    sphere_diameter_1 = sphere_radius_1 * 2
    print(f"Diameter: {sphere_diameter_1:.2f}, Center[X, Y, Z]: {sphere_center_1}")
    
    # --- 5. 2回目の球面フィッティング (1回目フィットの物理座標基準) ---
    # 注意: 1回目のフィットで得られた物理中心を使うが、
    #      半径(px_diameter)はユーザー指定のものを流用している。
    # print("\n--- 2nd Fitting (1st Fit Center) ---")
    # non_wear_data, wear_data, center_phys, radius_phys = get_non_wear_point_cloud(
    #     all_point_cloud=all_point_cloud,
    #     px_center_x = sphere_center_1[0], # ここで入力するのはphysical座標
    #     px_center_y = sphere_center_1[1],
    #     px_diameter = PX_DIAMETER, # ユーザー指定の直径をピクセルとして扱う
    #     microns_per_pixel_x = 1, # physical座標を直接使うためスケールを1に
    #     microns_per_pixel_y = 1,
    #     physical_origin_x = 0,   # physical座標を直接使うためオリジンを0に
    #     physical_origin_y = 0
    # )

    # sphere_radius_2, sphere_center_2 = sphere_fit(non_wear_data)
    # sphere_diameter_2 = sphere_radius_2 * 2
    # print(f"Diameter: {sphere_diameter_2:.2f}, Center[X, Y, Z]: {sphere_center_2}")
    

    # --- 7. 摩耗体積の計算 ---
    
    # 最終的な球パラメータに基づき、摩耗領域「内」の点群から「真の摩耗点群」を抽出
    # (球の上面よりZ座標が低い点群)
    real_wear_point_cloud, unextracted_wear_point_cloud = extract_real_wear_points(
        wear_data, 
        sphere_center_1, 
        sphere_diameter_1
    )

    # 単位面積を計算 (ピクセル->ミクロンのスケールから)
    unit_area = MICRONS_PER_PIXEL_X * MICRONS_PER_PIXEL_Y
    
    # 摩耗体積を計算
    total_wear_value = calculate_total_wear_volume(
        real_wear_point_cloud, 
        sphere_center_1, 
        sphere_diameter_1, 
        unit_area
    )
    
    print(f"\nTotal wear value = {total_wear_value:.2f} (μm^3)")
    
    # --- 8. 結果の可視化 ---
    # 最終的な摩耗領域（center_phys, radius_phys）と、
    # 摩耗体積計算から除外された点（unextracted_wear_point_cloud）を表示
    visualize_point_cloud(
        image_size_physical_x, 
        image_size_physical_y, 
        center_phys, # 2回目のget_non_wear_point_cloudで定義された中心
        radius_phys, # 2回目のget_non_wear_point_cloudで定義された半径
        img_filepath, 
        unextracted_wear_point_cloud
    )

    # --- 9. 断面の可視化 (追加機能) ---
    # 最終的な球パラメータ (sphere_center_2, sphere_radius_2) と
    # 全点群 (all_point_cloud) を使って断面を表示
    visualize_cross_sections(
        all_point_cloud=all_point_cloud,
        sphere_center=sphere_center_1,
        sphere_radius=sphere_radius_1
    )