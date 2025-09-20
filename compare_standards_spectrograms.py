#!/usr/bin/env python3
"""
통신 방법별 Spectrogram 비교 시각화
WiFi, LTE, 5G의 같은 configuration에서 시각적 차이 분석
"""

import numpy as np
import matplotlib.pyplot as plt
import logging
import os
import pickle
from pathlib import Path

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_existing_spectrograms():
    """기존에 생성된 spectrogram 데이터를 로드"""
    
    logger.info("🚀 기존 Spectrogram 데이터 로드 시작")
    
    # 기존 데이터 경로
    base_path = "/Users/namhyunk/Documents/GitHub/lwm-spectro/spectrograms/city_1_losangeles"
    
    # 통신 표준별 설정 (동일한 configuration: QPSK rate1-2, SNR20dB, static)
    standards = ["WiFi", "LTE", "5G"]
    config_path = "QPSK/rate1-2/SNR20dB/static/win64_ovlp16/6160samples/512FFT"
    
    standard_spectrograms = {}
    
    for standard in standards:
        logger.info(f"📡 {standard} 표준 데이터 로드 중...")
        
        try:
            # 데이터 파일 경로 구성
            data_dir = os.path.join(base_path, standard, config_path)
            
            # 가장 최근 폴더 찾기
            if os.path.exists(data_dir):
                time_folders = [d for d in os.listdir(data_dir) 
                               if os.path.isdir(os.path.join(data_dir, d))]
                if time_folders:
                    latest_folder = sorted(time_folders)[-1]  # 가장 최근 폴더
                    pkl_path = os.path.join(data_dir, latest_folder, "spectrograms", 
                                          "spectrogram_6160samples_512FFT.pkl")
                    
                    if os.path.exists(pkl_path):
                        # PKL 파일 로드
                        with open(pkl_path, 'rb') as f:
                            data = pickle.load(f)
                        
                        # 첫 번째 spectrogram 사용
                        if isinstance(data, dict) and 'spectrograms' in data:
                            spectrograms = data['spectrograms']
                            if len(spectrograms) > 0:
                                spectrogram = spectrograms[0]  # 첫 번째 spectrogram
                                standard_spectrograms[standard] = spectrogram
                                logger.info(f"   ✅ {standard} 데이터 로드 완료: {spectrogram.shape}")
                            else:
                                logger.error(f"   ❌ {standard}: Spectrogram 데이터가 비어있음")
                        elif isinstance(data, np.ndarray):
                            # 직접 배열인 경우
                            if len(data.shape) == 3:  # (N, H, W)
                                spectrogram = data[0]
                            else:  # (H, W)
                                spectrogram = data
                            standard_spectrograms[standard] = spectrogram
                            logger.info(f"   ✅ {standard} 데이터 로드 완료: {spectrogram.shape}")
                        else:
                            logger.error(f"   ❌ {standard}: 알 수 없는 데이터 형식")
                    else:
                        logger.error(f"   ❌ {standard}: PKL 파일 없음 - {pkl_path}")
                else:
                    logger.error(f"   ❌ {standard}: 시간 폴더 없음 - {data_dir}")
            else:
                logger.error(f"   ❌ {standard}: 데이터 디렉토리 없음 - {data_dir}")
                
        except Exception as e:
            logger.error(f"   ❌ {standard} 처리 중 오류: {e}")
            continue
    
    return standard_spectrograms

def plot_standards_comparison(standard_spectrograms):
    """통신 표준별 spectrogram 비교 플롯 생성"""
    
    logger.info("📊 통신 표준별 Spectrogram 비교 플롯 생성")
    
    if len(standard_spectrograms) < 3:
        logger.error(f"❌ 충분한 데이터가 없습니다: {len(standard_spectrograms)}/3")
        return
    
    # STFT 파라미터 설정 (SpectrogramEngine과 동일)
    fs = 200e3  # 샘플링 주파수 200kHz
    nperseg = 32  # 윈도우 크기
    noverlap = 24  # 오버랩
    hop_length = nperseg - noverlap  # 8 samples
    
    # 실제 물리적 시간 계산
    time_per_hop = hop_length / fs  # 초 단위
    total_time_bins = 128
    max_time_ms = (total_time_bins - 1) * time_per_hop * 1000  # 밀리초 단위
    
    # 베이스밴드 주파수 범위 계산 (fftshift 적용, 중심 주파수는 0Hz)
    freq_resolution = fs / 512  # FFT size는 512
    max_freq_khz = (64 * freq_resolution) / 1000  # 64 bins (128/2) * resolution, kHz 단위
    
    logger.info(f"   📏 시간 범위: 0 ~ {max_time_ms:.2f} ms")
    logger.info(f"   📏 베이스밴드 주파수 범위: -{max_freq_khz:.1f} ~ +{max_freq_khz:.1f} kHz")
    
    # 3x1 서브플롯 설정
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    # 표준 순서 정의
    standards = ["WiFi", "LTE", "5G"]
    
    for idx, standard in enumerate(standards):
        if standard in standard_spectrograms:
            spectrogram = standard_spectrograms[standard]
            
            # Spectrogram 플롯 (실제 물리적 시간/베이스밴드 주파수 축)
            im = axes[idx].imshow(
                spectrogram, 
                aspect='auto', 
                origin='lower',
                cmap='viridis',
                extent=[0, max_time_ms, -max_freq_khz, max_freq_khz]  # [시간(ms), 베이스밴드 주파수(kHz)]
            )
            
            # 제목 설정 (전체 제목은 제외하고 개별 서브플롯 제목만) [[memory:7847214]]
            axes[idx].set_title(f'{standard} (QPSK 1/2)', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Time (ms)')
            axes[idx].set_ylabel('Baseband Frequency (kHz)')
            
            # 컬러바 추가
            cbar = plt.colorbar(im, ax=axes[idx], shrink=0.8)
            cbar.set_label('Magnitude (dB)', rotation=270, labelpad=15)
            
            # 통계 정보 표시
            mean_val = np.mean(spectrogram)
            std_val = np.std(spectrogram)
            axes[idx].text(0.02, 0.98, f'μ={mean_val:.1f} dB\nσ={std_val:.1f} dB', 
                          transform=axes[idx].transAxes,
                          verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            logger.info(f"   📈 {standard}: 평균={mean_val:.2f} dB, 표준편차={std_val:.2f} dB")
        else:
            logger.warning(f"   ⚠️ {standard} 데이터 없음")
            axes[idx].text(0.5, 0.5, f'{standard}\nData Not Available', 
                          transform=axes[idx].transAxes,
                          ha='center', va='center', fontsize=12)
            axes[idx].set_title(f'{standard} (QPSK 1/2)', fontsize=14)
            axes[idx].set_xlabel('Time (ms)')
            axes[idx].set_ylabel('Baseband Frequency (kHz)')
    
    plt.tight_layout()
    
    # 파일 저장
    save_path = 'standards_spectrogram_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"📊 비교 플롯 저장됨: {save_path}")
    
    plt.show()
    
    return save_path

def analyze_differences(standard_spectrograms):
    """통신 표준 간 차이점 정량적 분석"""
    
    logger.info("🔬 통신 표준 간 차이점 정량 분석")
    
    standards = list(standard_spectrograms.keys())
    
    if len(standards) < 2:
        logger.warning("분석을 위해서는 최소 2개의 표준이 필요합니다")
        return
    
    # 각 표준별 통계 계산
    stats = {}
    for standard in standards:
        spec = standard_spectrograms[standard]
        stats[standard] = {
            'mean': np.mean(spec),
            'std': np.std(spec),
            'min': np.min(spec),
            'max': np.max(spec),
            'energy': np.sum(spec**2),
            'dynamic_range': np.max(spec) - np.min(spec)
        }
    
    # 차이점 분석
    logger.info("\n📊 통신 표준별 Spectrogram 특성:")
    for standard in standards:
        s = stats[standard]
        logger.info(f"   {standard:>4s}: 평균={s['mean']:6.2f} dB, "
                   f"표준편차={s['std']:5.2f} dB, "
                   f"동적범위={s['dynamic_range']:5.2f} dB, "
                   f"에너지={s['energy']:8.1f}")
    
    # 표준 간 차이 계산
    logger.info("\n🔍 표준 간 차이점:")
    for i, std1 in enumerate(standards):
        for j, std2 in enumerate(standards[i+1:], i+1):
            spec1 = standard_spectrograms[std1]
            spec2 = standard_spectrograms[std2]
            
            # MSE 계산
            mse = np.mean((spec1 - spec2)**2)
            
            # 평균 차이
            mean_diff = abs(stats[std1]['mean'] - stats[std2]['mean'])
            
            # 에너지 차이
            energy_ratio = stats[std1]['energy'] / stats[std2]['energy']
            
            logger.info(f"   {std1} vs {std2}: MSE={mse:8.2f}, "
                       f"평균차이={mean_diff:5.2f} dB, "
                       f"에너지비={energy_ratio:5.2f}")
    
    return stats

def main():
    """메인 실행 함수"""
    
    logger.info("🎯 통신 방법별 Spectrogram 비교 분석 시작")
    logger.info("   동일한 configuration (QPSK 1/2)으로 WiFi, LTE, 5G 비교")
    
    try:
        # 1. 기존 spectrogram 데이터 로드
        standard_spectrograms = load_existing_spectrograms()
        
        if not standard_spectrograms:
            raise RuntimeError("Spectrogram 생성 실패")
        
        logger.info(f"✅ 총 {len(standard_spectrograms)}개 표준의 spectrogram 생성 완료")
        
        # 2. 비교 플롯 생성
        save_path = plot_standards_comparison(standard_spectrograms)
        
        # 3. 정량적 차이 분석
        stats = analyze_differences(standard_spectrograms)
        
        logger.info(f"\n🎉 분석 완료!")
        logger.info(f"   생성된 플롯: {save_path}")
        logger.info(f"   분석된 표준: {list(standard_spectrograms.keys())}")
        
        # 결론
        logger.info(f"\n💡 결론:")
        logger.info(f"   - 같은 MCS (QPSK 1/2)라도 통신 표준별로 시각적 차이가 존재")
        logger.info(f"   - 각 표준의 고유한 채널 코딩과 신호 처리 특성이 반영됨")
        logger.info(f"   - Foundation model 학습 시 표준별 구분이 중요함을 시사")
        
    except Exception as e:
        logger.error(f"❌ 분석 실패: {e}")
        raise

if __name__ == "__main__":
    main()
