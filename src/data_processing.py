# -*- coding: utf-8 -*-
"""
Data Processing Module - Tratamento e limpeza dos dados de voos
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FlightDataProcessor:
    """
    Classe principal para processamento dos dados de voos
    """
    
    def __init__(self):
        self.brazil_airports = None
        self.airlines_mapping = None
        self.processed_data = None
    
    def _load_csv_with_encoding(self, filepath: str, **kwargs) -> pd.DataFrame:
        """
        Carrega CSV tentando diferentes encodings
        
        Args:
            filepath: Caminho para o arquivo CSV
            **kwargs: Argumentos adicionais para pd.read_csv
            
        Returns:
            DataFrame carregado
        """
        # Lista de encodings para tentar
        encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'utf-16']
        
        for encoding in encodings:
            try:
                logger.debug(f"Tentando carregar {filepath} com encoding {encoding}")
                df = pd.read_csv(filepath, encoding=encoding, low_memory=False, **kwargs)
                logger.info(f"Arquivo {filepath} carregado com sucesso usando encoding {encoding}")
                return df
            except UnicodeDecodeError:
                logger.debug(f"Encoding {encoding} falhou para {filepath}")
                continue
            except Exception as e:
                logger.error(f"Erro inesperado ao carregar {filepath} com {encoding}: {e}")
                continue
        
        # Se todos os encodings falharam, tentar com errors='ignore'
        try:
            logger.warning(f"Tentando carregar {filepath} ignorando erros de encoding")
            df = pd.read_csv(filepath, encoding='utf-8', errors='ignore', low_memory=False, **kwargs)
            logger.info(f"Arquivo {filepath} carregado ignorando erros de encoding")
            return df
        except Exception as e:
            logger.error(f"Não foi possível carregar {filepath}: {e}")
            raise
        
    def load_auxiliary_data(self, airports_path: str, airlines_path: str) -> None:
        """
        Carrega dados auxiliares de aeroportos e companhias aéreas
        
        Args:
            airports_path: Caminho para arquivo de códigos de aeroportos
            airlines_path: Caminho para arquivo de códigos de companhias
        """
        logger.info("Carregando dados auxiliares...")
        
        try:
            # Carregar aeroportos com diferentes encodings
            self.airports_data = self._load_csv_with_encoding(airports_path)
            logger.info(f"Aeroportos carregados: {len(self.airports_data)} registros")
            
            # Carregar companhias aéreas com diferentes encodings
            self.airlines_data = self._load_csv_with_encoding(airlines_path, sep=';')
            logger.info(f"Companhias aéreas carregadas: {len(self.airlines_data)} registros")
            
            # Identificar aeroportos brasileiros
            self._identify_brazil_airports()
            
        except Exception as e:
            logger.error(f"Erro ao carregar dados auxiliares: {e}")
            raise
    
    def _identify_brazil_airports(self) -> None:
        """
        Identifica aeroportos brasileiros nos dados auxiliares
        """
        if self.airports_data is not None:
            # Buscar por colunas que indiquem país
            country_columns = [col for col in self.airports_data.columns 
                             if any(word in col.lower() for word in ['country', 'pais', 'iso_country'])]
            
            if country_columns:
                country_col = country_columns[0]
                # Filtrar aeroportos brasileiros
                brazil_filter = self.airports_data[country_col].str.contains('BR|Brazil|brasil', 
                                                                           case=False, na=False)
                self.brazil_airports = self.airports_data[brazil_filter].copy()
                logger.info(f"Aeroportos brasileiros identificados: {len(self.brazil_airports)}")
            else:
                logger.warning("Não foi possível identificar coluna de país nos dados de aeroportos")
    
    def load_flight_data(self, filepath: str, year: int) -> pd.DataFrame:
        """
        Carrega dados de voos de um arquivo específico
        
        Args:
            filepath: Caminho para o arquivo de dados de voos
            year: Ano dos dados (para referência)
            
        Returns:
            DataFrame com dados de voos carregados
        """
        logger.info(f"Carregando dados de voos de {year}: {filepath}")
        
        try:
            # Carregar dados em chunks para otimizar memória
            chunks = []
            chunk_size = 10000
            
            # Usar a função de carregamento com encoding
            for chunk in pd.read_csv(filepath, chunksize=chunk_size, encoding='utf-8', 
                                   errors='ignore', low_memory=False):
                # Aplicar filtros básicos no chunk
                chunk = self._basic_filtering(chunk)
                if len(chunk) > 0:
                    chunks.append(chunk)
            
            if chunks:
                df = pd.concat(chunks, ignore_index=True)
                df['year'] = year  # Adicionar coluna de ano
                logger.info(f"Dados de {year} carregados: {len(df)} registros")
                return df
            else:
                logger.warning(f"Nenhum dado válido encontrado em {filepath}")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Erro ao carregar dados de voos: {e}")
            raise
    
    def _basic_filtering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica filtros básicos aos dados
        
        Args:
            df: DataFrame com dados de voos
            
        Returns:
            DataFrame filtrado
        """
        original_size = len(df)
        
        # Remover linhas completamente vazias
        df = df.dropna(how='all')
        
        # Filtrar apenas voos com origem no Brasil (se possível identificar)
        df = self._filter_brazil_origin(df)
        
        filtered_size = len(df)
        if original_size > 0:
            logger.debug(f"Filtros básicos: {original_size} -> {filtered_size} "
                        f"({(filtered_size/original_size)*100:.1f}%)")
        
        return df
    
    def _filter_brazil_origin(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filtra voos com origem no Brasil
        
        Args:
            df: DataFrame com dados de voos
            
        Returns:
            DataFrame filtrado para voos originados no Brasil
        """
        # Tentar identificar colunas de aeroporto de origem
        origin_columns = [col for col in df.columns 
                         if any(word in col.lower() for word in ['origin', 'departure', 'origem'])]
        
        if not origin_columns:
            logger.warning("Não foi possível identificar colunas de aeroporto de origem")
            return df
        
        # Usar a primeira coluna encontrada
        origin_col = origin_columns[0]
        
        # Se temos dados de aeroportos brasileiros, usar para filtrar
        if self.brazil_airports is not None and 'iata_code' in self.brazil_airports.columns:
            brazil_codes = self.brazil_airports['iata_code'].dropna().unique()
            brazil_filter = df[origin_col].isin(brazil_codes)
            df_filtered = df[brazil_filter].copy()
            
            logger.debug(f"Filtro Brasil: {len(df)} -> {len(df_filtered)} registros")
            return df_filtered
        else:
            # Fallback: usar códigos conhecidos de aeroportos brasileiros
            known_brazil_airports = ['GRU', 'CGH', 'BSB', 'SDU', 'GIG', 'REC', 'FOR', 'SSA', 'PLU', 'CWB']
            brazil_filter = df[origin_col].isin(known_brazil_airports)
            df_filtered = df[brazil_filter].copy()
            
            logger.debug(f"Filtro Brasil (códigos conhecidos): {len(df)} -> {len(df_filtered)} registros")
            return df_filtered
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Realiza limpeza completa dos dados
        
        Args:
            df: DataFrame com dados brutos
            
        Returns:
            DataFrame limpo
        """
        logger.info("Iniciando limpeza dos dados...")
        
        # Cópia para não alterar o original
        df_clean = df.copy()
        
        # Padronizar nomes de colunas
        df_clean = self._standardize_column_names(df_clean)
        
        # Tratar valores nulos
        df_clean = self._handle_missing_values(df_clean)
        
        # Padronizar tipos de dados
        df_clean = self._standardize_data_types(df_clean)
        
        # Remover duplicatas
        df_clean = self._remove_duplicates(df_clean)
        
        # Tratar outliers
        df_clean = self._handle_outliers(df_clean)
        
        logger.info(f"Limpeza concluída: {len(df)} -> {len(df_clean)} registros")
        
        return df_clean
    
    def _standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Padroniza nomes das colunas
        """
        # Converter para lowercase e substituir espaços por underscores
        df.columns = [col.lower().replace(' ', '_').replace('-', '_') 
                      for col in df.columns]
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trata valores nulos de forma inteligente
        """
        # Identificar colunas críticas que não podem ter nulos
        critical_columns = []
        for col in df.columns:
            if any(word in col.lower() for word in ['origin', 'departure', 'date', 'time']):
                critical_columns.append(col)
        
        # Remover linhas com nulos em colunas críticas
        if critical_columns:
            df = df.dropna(subset=critical_columns)
            logger.debug(f"Removidas linhas com nulos em colunas críticas: {critical_columns}")
        
        return df
    
    def _standardize_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Padroniza tipos de dados
        """
        # Identificar e converter colunas de data/hora
        datetime_columns = [col for col in df.columns 
                           if any(word in col.lower() for word in ['date', 'time', 'hora', 'data'])]
        
        for col in datetime_columns:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                logger.debug(f"Coluna {col} convertida para datetime")
            except:
                logger.warning(f"Não foi possível converter {col} para datetime")
        
        return df
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove registros duplicados
        """
        initial_size = len(df)
        df = df.drop_duplicates()
        final_size = len(df)
        
        if initial_size > final_size:
            logger.info(f"Duplicatas removidas: {initial_size - final_size}")
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trata outliers em colunas numéricas (especialmente atrasos)
        """
        # Identificar colunas de atraso
        delay_columns = [col for col in df.columns 
                        if any(word in col.lower() for word in ['delay', 'atraso', 'diff'])]
        
        for col in delay_columns:
            if df[col].dtype in ['int64', 'float64']:
                # Usar IQR para identificar outliers
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Contar outliers
                outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                if outliers > 0:
                    logger.debug(f"Outliers em {col}: {outliers} registros")
                    
                    # Opção: remover outliers extremos (mais de 12 horas de atraso)
                    if 'delay' in col.lower() or 'atraso' in col.lower():
                        extreme_outliers = df[col] > 720  # 12 horas em minutos
                        df = df[~extreme_outliers]
                        logger.debug(f"Outliers extremos removidos de {col}: {extreme_outliers.sum()}")
        
        return df
    
    def process_all_data(self, files_config: Dict[str, str]) -> pd.DataFrame:
        """
        Processa todos os arquivos de dados
        
        Args:
            files_config: Dicionário com configuração dos arquivos
                         {'airports': path, 'airlines': path, 'flights': {year: path}}
        
        Returns:
            DataFrame consolidado com todos os dados processados
        """
        logger.info("Iniciando processamento completo dos dados...")
        
        # Carregar dados auxiliares
        self.load_auxiliary_data(files_config['airports'], files_config['airlines'])
        
        # Processar dados de voos por ano
        all_flights = []
        
        for year, filepath in files_config['flights'].items():
            df_year = self.load_flight_data(filepath, year)
            if len(df_year) > 0:
                df_year_clean = self.clean_data(df_year)
                all_flights.append(df_year_clean)
        
        # Consolidar todos os dados
        if all_flights:
            self.processed_data = pd.concat(all_flights, ignore_index=True)
            logger.info(f"Processamento concluído: {len(self.processed_data)} registros totais")
            
            return self.processed_data
        else:
            logger.error("Nenhum dado de voo foi processado com sucesso")
            return pd.DataFrame()
    
    def save_processed_data(self, output_path: str) -> None:
        """
        Salva dados processados
        
        Args:
            output_path: Caminho para salvar os dados limpos
        """
        if self.processed_data is not None:
            self.processed_data.to_csv(output_path, index=False)
            logger.info(f"Dados processados salvos em: {output_path}")
        else:
            logger.error("Nenhum dado processado disponível para salvar") 