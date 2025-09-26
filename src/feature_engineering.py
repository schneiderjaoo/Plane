# -*- coding: utf-8 -*-
"""
Feature Engineering Module - Criação de features para análise dos dados de voos
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class FlightFeatureEngineer:
    """
    Classe para engenharia de features dos dados de voos
    """
    
    def __init__(self):
        self.delay_thresholds = {
            'sem_atraso': 0,
            'leve': 15,      # 15 minutos
            'moderado': 60,   # 1 hora
            'severo': 180     # 3 horas
        }
        
    def create_temporal_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        """
        Cria features temporais baseadas na coluna de data/hora
        
        Args:
            df: DataFrame com dados de voos
            datetime_col: Nome da coluna com data/hora
            
        Returns:
            DataFrame com features temporais adicionadas
        """
        logger.info("Criando features temporais...")
        
        df = df.copy()
        
        # Garantir que a coluna seja datetime
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        
        # Features básicas de tempo
        df['ano'] = df[datetime_col].dt.year
        df['mes'] = df[datetime_col].dt.month
        df['dia'] = df[datetime_col].dt.day
        df['dia_semana'] = df[datetime_col].dt.dayofweek  # 0=Segunda, 6=Domingo
        df['dia_semana_nome'] = df[datetime_col].dt.day_name()
        df['hora'] = df[datetime_col].dt.hour
        df['minuto'] = df[datetime_col].dt.minute
        
        # Features derivadas
        df['trimestre'] = df[datetime_col].dt.quarter
        df['semana_ano'] = df[datetime_col].dt.isocalendar().week
        df['dia_ano'] = df[datetime_col].dt.dayofyear
        
        # Classificação de períodos do dia
        df['periodo_dia'] = df['hora'].apply(self._classify_time_period)
        
        # Classificação de estações do ano (hemisfério sul)
        df['estacao'] = df['mes'].apply(self._classify_season_south)
        
        # Features de fim de semana
        df['eh_fim_semana'] = df['dia_semana'].isin([5, 6])  # Sábado e Domingo
        df['eh_sexta'] = df['dia_semana'] == 4
        
        # Features de feriados (básico)
        df['eh_feriado'] = self._identify_holidays(df[datetime_col])
        
        logger.info("Features temporais criadas com sucesso")
        return df
    
    def _classify_time_period(self, hour: int) -> str:
        """
        Classifica período do dia baseado na hora
        """
        if pd.isna(hour):
            return 'desconhecido'
        elif 0 <= hour < 6:
            return 'madrugada'
        elif 6 <= hour < 12:
            return 'manha'
        elif 12 <= hour < 18:
            return 'tarde'
        else:
            return 'noite'
    
    def _classify_season_south(self, month: int) -> str:
        """
        Classifica estação do ano para hemisfério sul
        """
        if pd.isna(month):
            return 'desconhecido'
        elif month in [12, 1, 2]:
            return 'verao'
        elif month in [3, 4, 5]:
            return 'outono'
        elif month in [6, 7, 8]:
            return 'inverno'
        else:
            return 'primavera'
    
    def _identify_holidays(self, datetime_series: pd.Series) -> pd.Series:
        """
        Identifica feriados básicos (apenas alguns fixos)
        """
        # Criar uma série booleana para feriados
        is_holiday = pd.Series(False, index=datetime_series.index)
        
        # Feriados fixos básicos
        fixed_holidays = [
            (1, 1),   # Ano Novo
            (4, 21),  # Tiradentes
            (9, 7),   # Independência
            (10, 12), # Nossa Senhora Aparecida
            (11, 2),  # Finados
            (11, 15), # Proclamação da República
            (12, 25), # Natal
        ]
        
        for month, day in fixed_holidays:
            holiday_mask = (datetime_series.dt.month == month) & (datetime_series.dt.day == day)
            is_holiday |= holiday_mask
        
        return is_holiday
    
    def create_delay_features(self, df: pd.DataFrame, delay_col: str) -> pd.DataFrame:
        """
        Cria features relacionadas a atrasos
        
        Args:
            df: DataFrame com dados de voos
            delay_col: Nome da coluna com tempo de atraso
            
        Returns:
            DataFrame com features de atraso adicionadas
        """
        logger.info("Criando features de atraso...")
        
        df = df.copy()
        
        # Garantir que a coluna de atraso seja numérica
        df[delay_col] = pd.to_numeric(df[delay_col], errors='coerce')
        
        # Classificação de atraso
        df['categoria_atraso'] = df[delay_col].apply(self._classify_delay)
        
        # Features binárias
        df['tem_atraso'] = df[delay_col] > self.delay_thresholds['sem_atraso']
        df['atraso_leve'] = (df[delay_col] > self.delay_thresholds['sem_atraso']) & \
                           (df[delay_col] <= self.delay_thresholds['leve'])
        df['atraso_moderado'] = (df[delay_col] > self.delay_thresholds['leve']) & \
                               (df[delay_col] <= self.delay_thresholds['moderado'])
        df['atraso_severo'] = df[delay_col] > self.delay_thresholds['moderado']
        
        # Atraso em horas (para melhor interpretação)
        df['atraso_horas'] = df[delay_col] / 60
        
        # Logaritmo do atraso (para análises que precisam de distribuição mais normal)
        df['log_atraso'] = np.log1p(df[delay_col].clip(lower=0))
        
        logger.info("Features de atraso criadas com sucesso")
        return df
    
    def _classify_delay(self, delay_minutes: float) -> str:
        """
        Classifica o atraso em categorias
        """
        if pd.isna(delay_minutes):
            return 'desconhecido'
        elif delay_minutes <= self.delay_thresholds['sem_atraso']:
            return 'sem_atraso'
        elif delay_minutes <= self.delay_thresholds['leve']:
            return 'leve'
        elif delay_minutes <= self.delay_thresholds['moderado']:
            return 'moderado'
        else:
            return 'severo'
    
    def create_airport_features(self, df: pd.DataFrame, airport_col: str, 
                              airports_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Cria features relacionadas aos aeroportos
        
        Args:
            df: DataFrame com dados de voos
            airport_col: Nome da coluna com código do aeroporto
            airports_data: DataFrame com informações dos aeroportos
            
        Returns:
            DataFrame com features de aeroporto adicionadas
        """
        logger.info("Criando features de aeroporto...")
        
        df = df.copy()
        
        # Mapeamento básico de regiões para aeroportos brasileiros conhecidos
        airport_regions = {
            'GRU': 'Sudeste', 'CGH': 'Sudeste', 'VCP': 'Sudeste',
            'SDU': 'Sudeste', 'GIG': 'Sudeste',
            'BSB': 'Centro-Oeste',
            'SSA': 'Nordeste', 'REC': 'Nordeste', 'FOR': 'Nordeste',
            'PLU': 'Sul', 'CWB': 'Sul', 'POA': 'Sul',
            'MAO': 'Norte', 'BEL': 'Norte'
        }
        
        # Adicionar região baseada no mapeamento
        df['regiao_origem'] = df[airport_col].map(airport_regions)
        df['regiao_origem'] = df['regiao_origem'].fillna('Outras')
        
        # Se temos dados detalhados dos aeroportos, usar
        if airports_data is not None:
            # Tentar fazer merge com dados dos aeroportos
            try:
                # Assumir que existe uma coluna de código IATA
                iata_col = None
                for col in airports_data.columns:
                    if 'iata' in col.lower() or 'code' in col.lower():
                        iata_col = col
                        break
                
                if iata_col:
                    airport_info = airports_data[[iata_col, 'municipality', 'iso_region']].copy()
                    airport_info.columns = [airport_col, 'cidade_origem', 'regiao_detalhada']
                    
                    df = df.merge(airport_info, on=airport_col, how='left')
                    logger.info("Informações detalhadas dos aeroportos adicionadas")
                    
            except Exception as e:
                logger.warning(f"Não foi possível adicionar informações detalhadas dos aeroportos: {e}")
        
        # Classificar aeroportos por tamanho (baseado em códigos conhecidos)
        major_airports = ['GRU', 'GIG', 'BSB', 'CGH', 'SDU']
        df['tipo_aeroporto'] = df[airport_col].apply(
            lambda x: 'grande' if x in major_airports else 'medio_pequeno'
        )
        
        logger.info("Features de aeroporto criadas com sucesso")
        return df
    
    def create_airline_features(self, df: pd.DataFrame, airline_col: str,
                              airlines_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Cria features relacionadas às companhias aéreas
        
        Args:
            df: DataFrame com dados de voos
            airline_col: Nome da coluna com código da companhia
            airlines_data: DataFrame com informações das companhias
            
        Returns:
            DataFrame com features de companhia adicionada
        """
        logger.info("Criando features de companhia aérea...")
        
        df = df.copy()
        
        # Se temos dados das companhias, fazer merge
        if airlines_data is not None:
            try:
                # Tentar identificar colunas relevantes
                sigla_col = None
                nome_col = None
                
                for col in airlines_data.columns:
                    if 'sigla' in col.lower() or 'code' in col.lower():
                        sigla_col = col
                    elif 'nome' in col.lower() or 'name' in col.lower():
                        nome_col = col
                
                if sigla_col and nome_col:
                    airline_info = airlines_data[[sigla_col, nome_col]].copy()
                    airline_info.columns = [airline_col, 'nome_companhia']
                    
                    df = df.merge(airline_info, on=airline_col, how='left')
                    logger.info("Informações das companhias aéreas adicionadas")
                    
            except Exception as e:
                logger.warning(f"Não foi possível adicionar informações das companhias: {e}")
        
        # Classificar companhias por tipo (baseado em códigos conhecidos)
        major_airlines = ['TAM', 'GOL', 'AZU', 'GLO']  # Códigos comuns das principais
        df['tipo_companhia'] = df[airline_col].apply(
            lambda x: 'grande' if any(code in str(x).upper() for code in major_airlines) 
            else 'regional'
        )
        
        logger.info("Features de companhia aérea criadas com sucesso")
        return df
    
    def create_flight_type_features(self, df: pd.DataFrame, origin_col: str, 
                                  dest_col: str = None) -> pd.DataFrame:
        """
        Cria features relacionadas ao tipo de voo
        
        Args:
            df: DataFrame com dados de voos
            origin_col: Nome da coluna com aeroporto de origem
            dest_col: Nome da coluna com aeroporto de destino (opcional)
            
        Returns:
            DataFrame com features de tipo de voo adicionadas
        """
        logger.info("Criando features de tipo de voo...")
        
        df = df.copy()
        
        # Aeroportos brasileiros conhecidos
        brazilian_airports = ['GRU', 'CGH', 'VCP', 'SDU', 'GIG', 'BSB', 'SSA', 
                            'REC', 'FOR', 'PLU', 'CWB', 'POA', 'MAO', 'BEL']
        
        # Se temos coluna de destino, classificar tipo de voo
        if dest_col and dest_col in df.columns:
            df['eh_voo_domestico'] = (df[origin_col].isin(brazilian_airports)) & \
                                   (df[dest_col].isin(brazilian_airports))
            df['eh_voo_internacional'] = ~df['eh_voo_domestico']
        else:
            # Se não temos destino, assumir que todos são de origem Brasil (como filtrado)
            df['eh_voo_domestico'] = True
            df['eh_voo_internacional'] = False
        
        logger.info("Features de tipo de voo criadas com sucesso")
        return df
    
    def create_all_features(self, df: pd.DataFrame, config: Dict) -> pd.DataFrame:
        """
        Cria todas as features de uma vez
        
        Args:
            df: DataFrame com dados de voos
            config: Dicionário com configuração das colunas
                   {'datetime_col': str, 'delay_col': str, 'airport_col': str, etc.}
                   
        Returns:
            DataFrame com todas as features criadas
        """
        logger.info("Iniciando criação de todas as features...")
        
        df_features = df.copy()
        
        # Features temporais
        if 'datetime_col' in config and config['datetime_col'] in df.columns:
            df_features = self.create_temporal_features(df_features, config['datetime_col'])
        
        # Features de atraso
        if 'delay_col' in config and config['delay_col'] in df.columns:
            df_features = self.create_delay_features(df_features, config['delay_col'])
        
        # Features de aeroporto
        if 'airport_col' in config and config['airport_col'] in df.columns:
            airports_data = config.get('airports_data', None)
            df_features = self.create_airport_features(df_features, config['airport_col'], 
                                                     airports_data)
        
        # Features de companhia aérea
        if 'airline_col' in config and config['airline_col'] in df.columns:
            airlines_data = config.get('airlines_data', None)
            df_features = self.create_airline_features(df_features, config['airline_col'],
                                                     airlines_data)
        
        # Features de tipo de voo
        if 'origin_col' in config and config['origin_col'] in df.columns:
            dest_col = config.get('dest_col', None)
            df_features = self.create_flight_type_features(df_features, config['origin_col'],
                                                         dest_col)
        
        logger.info(f"Criação de features concluída. Colunas finais: {len(df_features.columns)}")
        
        return df_features
    
    def get_feature_summary(self, df: pd.DataFrame) -> Dict:
        """
        Gera um resumo das features criadas
        
        Args:
            df: DataFrame com features
            
        Returns:
            Dicionário com resumo das features
        """
        summary = {
            'total_columns': len(df.columns),
            'temporal_features': [],
            'delay_features': [],
            'categorical_features': [],
            'numerical_features': []
        }
        
        # Identificar tipos de features
        temporal_keywords = ['ano', 'mes', 'dia', 'hora', 'periodo', 'estacao', 'trimestre']
        delay_keywords = ['atraso', 'delay', 'categoria_atraso']
        
        for col in df.columns:
            col_lower = col.lower()
            
            if any(keyword in col_lower for keyword in temporal_keywords):
                summary['temporal_features'].append(col)
            elif any(keyword in col_lower for keyword in delay_keywords):
                summary['delay_features'].append(col)
            elif df[col].dtype == 'object' or df[col].dtype.name == 'category':
                summary['categorical_features'].append(col)
            elif df[col].dtype in ['int64', 'float64']:
                summary['numerical_features'].append(col)
        
        return summary 