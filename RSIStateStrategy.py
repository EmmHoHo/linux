# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement

from datetime import datetime
import json
import os
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
import talib.abstract as ta
from freqtrade.strategy.interface import IStrategy
from freqtrade.strategy import merge_informative_pair, DecimalParameter
from pandas import DataFrame


class RSIStateStrategy(IStrategy):
    """
    基于RSI状态管理的FreqTrade策略
    实现多时间框架RSI分析，使用JSON文件保存状态
    """
    
    # 策略基本设置
    INTERFACE_VERSION = 3
    
    # 时间框架设置
    timeframe = '4h'
    
    # 风险管理参数
    stoploss = -0.05  # 5% 止损
    
    # 止盈设置 (2% 止盈)
    minimal_roi = {
        "0": 0.02
    }
    
    # 杠杆设置
    leverage_num = 3
    
    # 仓位大小
    stake_amount = 'unlimited'
    
    # 状态文件路径
    STATE_FILE = 'RSI-state.json'
    
    # 启用卖出信号
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    
    # 启用多头和空头交易
    can_short = True
    
    # RSI参数
    rsi_period = 14
    rsi_overbought = 70
    rsi_oversold = 30
    
    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.state_file_path = os.path.join(os.getcwd(), self.STATE_FILE)
        self.current_state = self.load_state()
        
    def load_state(self) -> Dict[str, Any]:
        """
        从JSON文件加载状态
        """
        default_state = {
            "trend_direction": None,  # 'bullish' or 'bearish'
            "long_position": 0,       # 0: 无多仓, 1: 有多仓
            "short_position": 0,      # 0: 无空仓, 1: 有空仓
            "last_update": None
        }
        
        try:
            if os.path.exists(self.state_file_path):
                with open(self.state_file_path, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    # 确保所有必需的键都存在
                    for key in default_state:
                        if key not in state:
                            state[key] = default_state[key]
                    return state
            else:
                self.save_state(default_state)
                return default_state
        except Exception as e:
            self.logger.error(f"Error loading state file: {e}")
            return default_state
    
    def save_state(self, state: Optional[Dict[str, Any]] = None) -> None:
        """
        保存状态到JSON文件
        """
        if state is None:
            state = self.current_state
            
        state['last_update'] = datetime.now().isoformat()
        
        try:
            with open(self.state_file_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Error saving state file: {e}")
    
    def update_trend_direction(self, rsi_12h: float) -> bool:
        """
        根据RSI-12H更新趋势方向
        返回True如果趋势发生了变化
        """
        old_trend = self.current_state['trend_direction']
        
        if rsi_12h > self.rsi_overbought:
            new_trend = 'bearish'
        elif rsi_12h < self.rsi_oversold:
            new_trend = 'bullish'
        else:
            # 如果RSI在30-70之间，保持当前趋势
            new_trend = old_trend
            
        if new_trend != old_trend and new_trend is not None:
            self.current_state['trend_direction'] = new_trend
            self.save_state()
            self.logger.info(f"Trend direction changed from {old_trend} to {new_trend} (RSI-12H: {rsi_12h:.2f})")
            return True
        
        return False
    
    def informative_pairs(self):
        """
        定义需要的信息性货币对
        """
        pairs = self.dp.current_whitelist()
        informative_pairs = []
        
        for pair in pairs:
            informative_pairs.append((pair, '12h'))  # RSI-12H
            informative_pairs.append((pair, '6h'))   # RSI-6H
            
        return informative_pairs
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        填充技术指标
        """
        # 计算4H RSI
        dataframe['rsi_4h'] = ta.RSI(dataframe, timeperiod=self.rsi_period)
        
        # 获取12H RSI数据
        informative_12h = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe='12h')
        informative_12h['rsi_12h'] = ta.RSI(informative_12h, timeperiod=self.rsi_period)
        dataframe = merge_informative_pair(dataframe, informative_12h, self.timeframe, '12h', ffill=True)
        
        # 获取6H RSI数据
        informative_6h = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe='6h')
        informative_6h['rsi_6h'] = ta.RSI(informative_6h, timeperiod=self.rsi_period)
        dataframe = merge_informative_pair(dataframe, informative_6h, self.timeframe, '6h', ffill=True)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        填充入场信号
        """
        dataframe['enter_long'] = 0
        dataframe['enter_short'] = 0
        
        for i in range(len(dataframe)):
            # 跳过缺失数据的行
            if pd.isna(dataframe.iloc[i]['rsi_12h']) or pd.isna(dataframe.iloc[i]['rsi_4h']):
                continue
                
            current_rsi_12h = dataframe.iloc[i]['rsi_12h']
            current_rsi_4h = dataframe.iloc[i]['rsi_4h']
            
            # 更新趋势方向
            self.update_trend_direction(current_rsi_12h)
            
            trend = self.current_state['trend_direction']
            
            if trend == 'bullish':
                # 大方向为多时的逻辑
                
                # 1) 如果RSI-4H<30且多仓状态为0，则下仓多单
                if (current_rsi_4h < self.rsi_oversold and 
                    self.current_state['long_position'] == 0):
                    dataframe.loc[i, 'enter_long'] = 1
                    self.current_state['long_position'] = 1
                    self.save_state()
                    self.logger.info(f"BULLISH TREND: Enter LONG (RSI-4H: {current_rsi_4h:.2f})")
                
                # 4) 如果RSI-4H>70且空仓状态为0，则下仓空单
                elif (current_rsi_4h > self.rsi_overbought and 
                      self.current_state['short_position'] == 0):
                    dataframe.loc[i, 'enter_short'] = 1
                    self.current_state['short_position'] = 1
                    self.save_state()
                    self.logger.info(f"BULLISH TREND: Enter SHORT (RSI-4H: {current_rsi_4h:.2f})")
                    
            elif trend == 'bearish':
                # 大方向为空时的逻辑
                
                # 1) 如果RSI-4H>70且空仓状态为0，则下仓空单
                if (current_rsi_4h > self.rsi_overbought and 
                    self.current_state['short_position'] == 0):
                    dataframe.loc[i, 'enter_short'] = 1
                    self.current_state['short_position'] = 1
                    self.save_state()
                    self.logger.info(f"BEARISH TREND: Enter SHORT (RSI-4H: {current_rsi_4h:.2f})")
                
                # 4) 如果RSI-4H<30且多仓状态为0，则下仓多单
                elif (current_rsi_4h < self.rsi_oversold and 
                      self.current_state['long_position'] == 0):
                    dataframe.loc[i, 'enter_long'] = 1
                    self.current_state['long_position'] = 1
                    self.save_state()
                    self.logger.info(f"BEARISH TREND: Enter LONG (RSI-4H: {current_rsi_4h:.2f})")
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        填充出场信号
        """
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        
        for i in range(len(dataframe)):
            # 跳过缺失数据的行
            if (pd.isna(dataframe.iloc[i]['rsi_6h']) or 
                pd.isna(dataframe.iloc[i]['rsi_4h'])):
                continue
                
            current_rsi_6h = dataframe.iloc[i]['rsi_6h']
            current_rsi_4h = dataframe.iloc[i]['rsi_4h']
            
            trend = self.current_state['trend_direction']
            
            if trend == 'bullish':
                # 大方向为多时的平仓逻辑
                
                # 3) 如果RSI-6H>70且多仓状态为1，则立即平仓当前的多单
                if (current_rsi_6h > self.rsi_overbought and 
                    self.current_state['long_position'] == 1):
                    dataframe.loc[i, 'exit_long'] = 1
                    self.current_state['long_position'] = 0
                    self.save_state()
                    self.logger.info(f"BULLISH TREND: Exit LONG (RSI-6H: {current_rsi_6h:.2f})")
                
                # 2) 如果RSI-4H<30且空仓状态为1，则立即平仓当前的空单
                elif (current_rsi_4h < self.rsi_oversold and 
                      self.current_state['short_position'] == 1):
                    dataframe.loc[i, 'exit_short'] = 1
                    self.current_state['short_position'] = 0
                    self.save_state()
                    self.logger.info(f"BULLISH TREND: Exit SHORT (RSI-4H: {current_rsi_4h:.2f})")
                    
            elif trend == 'bearish':
                # 大方向为空时的平仓逻辑
                
                # 3) 如果RSI-6H<30且空仓状态为1，则立即平仓当前的空单
                if (current_rsi_6h < self.rsi_oversold and 
                    self.current_state['short_position'] == 1):
                    dataframe.loc[i, 'exit_short'] = 1
                    self.current_state['short_position'] = 0
                    self.save_state()
                    self.logger.info(f"BEARISH TREND: Exit SHORT (RSI-6H: {current_rsi_6h:.2f})")
                
                # 2) 如果RSI-4H>70且多仓状态为1，则立即平仓当前的多单
                elif (current_rsi_4h > self.rsi_overbought and 
                      self.current_state['long_position'] == 1):
                    dataframe.loc[i, 'exit_long'] = 1
                    self.current_state['long_position'] = 0
                    self.save_state()
                    self.logger.info(f"BEARISH TREND: Exit LONG (RSI-4H: {current_rsi_4h:.2f})")
        
        return dataframe
    
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str,
                 side: str, **kwargs) -> float:
        """
        设置杠杆倍数为3倍
        """
        return min(self.leverage_num, max_leverage)
    
    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                           proposed_stake: float, min_stake: Optional[float], max_stake: float,
                           leverage: float, entry_tag: Optional[str], side: str,
                           **kwargs) -> float:
        """
        自定义仓位大小
        """
        return proposed_stake
    
    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                   current_rate: float, current_profit: float, **kwargs):
        """
        自定义退出逻辑 - 这里可以添加额外的退出条件
        """
        return None