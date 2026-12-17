from typing import List, Dict
from itertools import chain
from collections import defaultdict, OrderedDict
import numpy as np
import pandas as pd
from datetime import date, timedelta, datetime
import logging
import copy

from . import data_inputs, evaluate_EWRs
#--------------------------------------------------------------------------------------------------

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())

def get_years(totalPossibleDays):
    return totalPossibleDays / 365.25

def get_frequency(eventYears:pd.Series, totalPossibleDays:pd.Series)-> int:
    '''Returns the frequency of years they occur in.
    
    Args:
        events (list): a list of years with events (0 for no event, 1 for event)
    Results:
        int: Frequency of years with events
    
    '''
    years = get_years(totalPossibleDays)
    return (eventYears / years * 100).round(0).astype(int)


def get_ewr_columns(ewr:str, cols:List) -> List:
    """Filter the columns of a particular ewr code in a list of 
    column names.

    Args:
        ewr (str): Ewr code
        cols (List): list of columns to search ewr pattern

    Returns:
        List: List of columns that matches the ewr code
    """
    return [c for c in cols if c.rsplit("_", 1)[0] == ewr]


def get_columns_attributes(cols: List)-> List:
    """Takes a list of columns with the pattern Code_Attribute
    and relates them returning only the Attribute name.

    Args:
        cols (List): DataFrame columns names as a list

    Returns:
        List: List of the column attribute stripped out of the ewr code
    """
    return [c.split("_")[-1] for c  in cols]

def get_ewrs(pu_df: pd.DataFrame)-> List:
    """Take a DataFrame with the location results and by searching its 
    column return a list with the unique name of ewrs on the results.

    Args:
        pu_df (pd.DataFrame): DataFrame with with location stats results

    Returns:
        List: Returns a list os unique ewrs present in the location results
    """
    cols = pu_df.columns.to_list()
    ewrs_set = set(["_".join(c.split("_")[:-1]) for c  in cols])
    return list(ewrs_set)

def pu_dfs_to_process(detailed_results: Dict)-> List[Dict]:
    """Take the detailed results dictionary of the ewr calculation run,
    either observed or scenario and unpack items into a list of items.
    Each item is a dictionary with the following keys.
                { "scenario" : scenario_name,
                  'Gauge' : gauge_id,
                  "PlanningUnit" : pu_name,
                  "pu_df : DataFrame}

    Args:
        detailed_results (Dict): Dictionary with the following structure
        { "scenario_name/or observed": {"gaugeID": {"pu_name": pu_DateFrame}
        
            }

        } 
        It packs in a dictionary all the gauge Code calculation for the scenario
        or observed dates run.

    Returns:
        List[Dict]: list of dict with the items to be processed
    """
    items_to_process = []
    for scenario in detailed_results:
        for gauge in detailed_results[scenario]:
            for pu in detailed_results[scenario][gauge]:
                item = {}
                item["scenario"] = scenario
                item['gauge'] = gauge
                item["pu"] = pu
                item["pu_df"] = detailed_results[scenario][gauge][pu]
                items_to_process.append(item)

    return items_to_process


def process_df(scenario:str, gauge:str, pu:str, pu_df: pd.DataFrame)-> pd.DataFrame:
    """Process all the pu_dfs into a tidy format

    Args:
        scenario (str): scenario name metadata
        Gauge (str): gauge name metadata
        PlanningUnit (str): planning unit name metadata
        pu_df (pd.DataFrame): DataFrame to be transformed

    Returns:
        pd.DataFrame: DataFrame with all processed pu_dfs into one.
    """
    ewrs = get_ewrs(pu_df)
    returned_dfs = []
    for ewr in ewrs:
        columns_ewr = get_ewr_columns(ewr, pu_df.columns.to_list())
        ewr_df = pu_df[columns_ewr]
        column_attributes = get_columns_attributes(ewr_df.columns.to_list())
        ewr_df.columns = column_attributes
        ewr_df = ewr_df.reset_index().rename(columns={"index":'Year'})
        ewr_df["Code"] = ewr
        ewr_df["scenario"] = scenario
        ewr_df['Gauge'] = gauge
        ewr_df["PlanningUnit"] = pu
        ewr_df = ewr_df.loc[:,~ewr_df.columns.duplicated()]
        returned_dfs.append(ewr_df)

    result = pd.concat(returned_dfs, ignore_index=True)
    result_filtered = result[~result['eventYears'].isna()]


    return result_filtered


def process_df_results(results_to_process: List[Dict])-> pd.DataFrame:
    """Manage the processing and concatenating the processed dfs into one
    single dataframe with the results of all ewr calculations.

    Args:
        results_to_process (List[Dict]): List with all items to process.

    Returns:
        pd.DataFrame: Single DataFrame with all the ewr results
    """
    returned_dfs = []
    for item in results_to_process:
        try:
            transformed_df = process_df(**item)
            returned_dfs.append(transformed_df)
        except Exception as e:
            log.error(f"Could not process due to {e}")
    return pd.concat(returned_dfs, ignore_index=True)

def get_events_to_process(gauge_events: dict)-> List:
    """Take the detailed gauge events results dictionary of the ewr calculation run,
    and unpack items into a list of items.
    Each item is a dictionary with the following keys.
                { "scenario" : scenario_name,
                  'Gauge' : gauge_id,
                  "PlanningUnit" : pu_name,
                  "Code": Code
                  "ewr_events" : yearly_events_dictionary}

    Args:
        gauge_events (dict): Gauge events captured by the ewr calculations.
        Dictionary with the following structure
        {'observed': {'419001': {'Keepit to Boggabri': {'CF1_a': ({2010: [],
                2011: [],
                2012: [],
                2013: [],
                2014: [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]},)}
                                }
                     }
        }
        It packs in a dictionary all the gauge ewr yearly events and threshold flows.

    Returns:
        List: list of dict with the items to be processed
    """
    items_to_process = []
    for scenario in gauge_events:
        for gauge in gauge_events[scenario]:
            for pu in gauge_events[scenario][gauge]:
                for ewr in gauge_events[scenario][gauge][pu]:
                    # print('#################################')
                    # print(gauge_events[scenario][gauge][pu][ewr])
                    # print(type(gauge_events[scenario][gauge][pu][ewr]))
                    # print('#################################')
                    try:
                        item = {}
                        item["scenario"] = scenario
                        item['gauge'] = gauge
                        item["pu"] = pu
                        item["ewr"] = ewr
                        item["ewr_events"] = gauge_events[scenario][gauge][pu][ewr]
                        items_to_process.append(item)
                    except Exception as e:
                        log.warning(f"no event for {scenario}-{pu}-{ewr}-{gauge} with error {e}")
                        continue
    return items_to_process


def count_events(yearly_events:dict)-> int:
    """count the events in a collection of years

    Args:
        yearly_events (dict): ewr yearly events dictionary of lists of lists
    Returns:
        int: count of length of all events in the collection of years
    """
    return sum([len(events) for events in yearly_events.values()])


def sum_events(yearly_events:dict)-> int:
    """sum the total event days in a collection of years

    Args:
        yearly_events (dict): ewr yearly events dictionary of lists of lists

    Returns:
        int: count of total days of all events in the collection of years
    """

    flattened_events = [list(chain(*events)) for events in yearly_events.values()]
    return len(list(chain(*flattened_events)))


def process_yearly_events(scenario:str, gauge:str, pu:str, ewr:str, ewr_events: Dict)-> pd.DataFrame:
    """process each item for the gauge and return the statistics in a DataFrame

    Args:
        scenario (str): scenario name metadata
        gauge (str): gauge name metadata
        PlanningUnit (str): planning unit name metadata
        Code (str): DataFrame to be transformed
        ewr_events (Dict): Dict with all yearly events list with date and flow/level 

    Returns:
        pd.DataFrame: DataFrame with events statistics
    """
    row_data = defaultdict(list)
    yearly_events = ewr_events
    total_events = count_events(yearly_events)
    total_event_days = sum_events(yearly_events)
    average_event_length = total_event_days/total_events if total_events else 0
    row_data['scenario'].append(scenario)
    row_data['Gauge'].append(gauge)
    row_data['PlanningUnit'].append(pu)
    row_data['Code'].append(ewr)
    row_data['totalEvents'].append(total_events)
    row_data['totalEventDays'].append(total_event_days)
    row_data['averageEventLength'].append(average_event_length)
    
    return pd.DataFrame(row_data)

def process_ewr_events_stats(events_to_process: List[Dict])-> pd.DataFrame:
    """Manage the processing of yearly events and concatenate into a
    single dataframe with the results of all ewr calculations.

    Args:
        events_to_process (List[Dict]): List with all items to process.

    Returns:
        pd.DataFrame: Single DataFrame with all the ewr events stats results
    """
    returned_dfs = []
    for item in events_to_process:
        row_data = process_yearly_events(**item)
        returned_dfs.append(row_data)
    return pd.concat(returned_dfs, ignore_index=True)

def process_all_yearly_events(scenario:str, gauge:str, pu:str, ewr:str, ewr_events: Dict)-> pd.DataFrame():
    """process each item for the gauge and return all events. Each event is a row with a start and end date
    duration and event length

    Args:
        scenario (str): scenario name metadata
        gauge (str): gauge name metadata
        PlanningUnit (str): planning unit name metadata
        Code (str): DataFrame to be transformed
        ewr_events (Dict): Dict with all yearly events list with date and flow/level
        

    Returns:
        pd.DataFrame: DataFrame with all events of Pu-Code-gauge combination
    """
    df_data = defaultdict(list)
    for year in ewr_events:
        for i, ev in enumerate(ewr_events[year]):
            start_date, _ = ev[0]
            end_date, _ = ev[-1]
            df_data["scenario"].append(scenario)
            df_data['Gauge'].append(gauge)
            df_data["PlanningUnit"].append(pu)
            df_data["Code"].append(ewr)
            df_data["waterYear"].append(year)
            df_data["startDate"].append(start_date )
            df_data["endDate"].append(end_date)
            df_data["eventDuration"].append((end_date - start_date).days + 1)
            df_data["eventLength"].append(len(ev)) 

        
    
    return pd.DataFrame(df_data)

def process_all_events_results(results_to_process: List[Dict])-> pd.DataFrame:
    """Manage the processing of yearly events and concatenate into a
    single dataframe with the results of all ewr calculations.

    Args:
        results_to_process (List[Dict]):List with all items to process.

    Returns:
        pd.DataFrame: Single DataFrame with all the ewr events
    """
    returned_dfs = []
    for item in results_to_process:
        try:
            df = process_all_yearly_events(**item)
            returned_dfs.append(df)
        except Exception as e:
            log.error(f"could not process due to {e}")
            continue
    return pd.concat(returned_dfs, ignore_index=True)

def fill_empty(df, columns):
    for col in columns:
        df[col] = df[col].apply(lambda x: x if x != '' else '0')
    return df

def join_ewr_parameters(cols_to_add:List, left_table:pd.DataFrame, left_on:List, 
                        selected_columns:List = None, renamed_columns:List = None,
                        parameter_sheet_path:str = None)-> pd.DataFrame:
    
    EWR_table = data_inputs.get_EWR_table(parameter_sheet_path)

    # EWR_table = fill_empty(EWR_table, ['TargetFrequency','MaxInter-event'])

    columns_right_table = ['Gauge','PlanningUnitName','Code']

    columns_right_table += cols_to_add

    EWR_table = EWR_table[columns_right_table]
    
    output_table = left_table.merge(EWR_table, 
                                                  'left',
                                                  left_on=left_on, 
                                                  right_on=['Gauge','PlanningUnitName','Code'])

    if selected_columns:
        output_table = output_table[selected_columns]

    if renamed_columns:    
        output_table.columns = renamed_columns

    return output_table

def sum_0(series:pd.Series) -> int:
    '''
    Custom agg function for counting occurences of 0's in a series
    
    Args:
        series (pd.Series): pandas series of 0s and 1s
ewr_event_statprocess
    Results:
        int: sum of 0s
    '''
    return series[series==0].count()

    # return series.value_counts()[0]


def summarise(input_dict:Dict , events:Dict, parameter_sheet_path:str = None)-> pd.DataFrame:
    """orchestrate the processing of the pu_dfs items and the gauge events and join
    in one summary DataFrame and join with ewr parameters for comparison

    Args:
        input_dict (Dict): DataFrame result by yearly with statistics for the ewr calculations.
        events (Dict): Gauge events captured by the ewr calculations.

    Returns:
        pd.DataFrame: Summary statistics for all ewr calculation for the whole period of the run
    """
    to_process = pu_dfs_to_process(input_dict)
    yearly_ewr_results = process_df_results(to_process)
    
    # aggregate by 'Gauge',"PlanningUnit","Code"
    final_summary_output = (yearly_ewr_results
    .groupby(["scenario",'Gauge',"PlanningUnit","Code"])
    .agg( EventYears = ("eventYears", 'sum'),
        #   Frequency = ("eventYears", lambda x: get_frequency(x, "totalPossibleDays")),
          AchievementCount = ("numAchieved", 'sum'),
          AchievementPerYear = ("numAchieved", 'mean'),
          EventCount = ("numEvents",'sum'),
          EventCountAll = ("numEventsAll",'sum'),
          EventsPerYear = ("numEvents",'mean'),
          EventsPerYearAll = ("numEventsAll",'mean'),
          ThresholdDays = ("totalEventDays", 'sum'),
        #   InterEventExceedingCount = ("rollingMaxInterEventAchieved", sum_0),#"maxInterEventDaysAchieved"
          NoDataDays =  ("missingDays" , 'sum'),
          TotalDays = ("totalPossibleDays" , 'sum'),
          )
    )

    final_summary_output["Frequency"] = get_frequency(
        final_summary_output["EventYears"],
        final_summary_output["TotalDays"]
    )
    # summarize gauge events
    
    events_to_process = get_events_to_process(events)
    ewr_event_stats = process_ewr_events_stats(events_to_process)
    
    # join summary with gauge events
    
    final_summary_output = final_summary_output.merge(ewr_event_stats, 
                                                      'left',
                                                      left_on=['scenario', 'Gauge','PlanningUnit','Code'], 
                                                      right_on=['scenario', 'Gauge','PlanningUnit',"Code"])
    # Join Ewr parameter to summary

    final_merged = join_ewr_parameters(cols_to_add=['TargetFrequency','MaxInter-event','Multigauge', 'State', 'SWSDLName'],
                                left_table=final_summary_output,
                                left_on=['Gauge','PlanningUnit','Code'],
                                selected_columns=["scenario",'Gauge',
                                                    'PlanningUnit', 'State', 'SWSDLName', 
                                                    'Code',
                                                    'Multigauge',
                                                    'EventYears',
                                                    'Frequency',
                                                    'TargetFrequency',
                                                    'AchievementCount',
                                                    'AchievementPerYear',
                                                    'EventCount',
                                                    'EventCountAll',
                                                    'EventsPerYear',
                                                    'EventsPerYearAll',
                                                    'averageEventLength',
                                                    'ThresholdDays',
                                                    # 'InterEventExceedingCount',
                                                    'MaxInter-event',
                                                    'NoDataDays',
                                                    'TotalDays'],
                                renamed_columns=['Scenario','Gauge', 'PlanningUnit', 'State', 'SWSDLName', 'Code', 'Multigauge','EventYears', 'Frequency', 'TargetFrequency',
                                    'AchievementCount', 'AchievementPerYear', 'EventCount', 'EventCountAll','EventsPerYear', 'EventsPerYearAll',
                                    'AverageEventLength', 'ThresholdDays', #'InterEventExceedingCount',
                                    'MaxInterEventYears', 'NoDataDays', 'TotalDays'],
                                    parameter_sheet_path=parameter_sheet_path)
    
    return final_merged

def filter_duplicate_start_dates(df: pd.DataFrame) -> pd.DataFrame:
    '''
    For those events that are recorded on a rolling basis at the end of the year - remove the duplicates.
    TODO: Make this filtering process more robust. Currently its just keeping the last one because
    this will be the longest event, but if for some reason the dataframe is reordered this will be
    tripped up.

    Args:
        events (pd.DataFrame): all events dataframe

    Results:
        pd.DataFrame: Updated all_events dataframe with duplicates removed

    '''

    df.drop_duplicates(subset = ['scenario', 'Gauge', 'PlanningUnit', 'Code', 'startDate'], keep='last', inplace=True)

    return df

def get_inter_events_date_ranges(events_date_rage:List[tuple], start_date: date, end_date: date) -> list:

    inter_events = []

    starting_period = start_date
    ending_period = end_date

    # assuming this list is sorted by start date then sort
    sorted_events_date_rage = sorted(events_date_rage, key=lambda x: x[0])

    starting = starting_period

    # get first event and in between inter events, excluding overlaps
    for event in sorted_events_date_rage:
        event_start, event_end = event

        if starting < event_start:
            inter_events.append( (starting, (event_start - timedelta(days=1))) )

        starting = event_end + timedelta(days=1)

    # get last inter event
    if starting < ending_period:
        inter_events.append(( starting, ending_period ))

    return inter_events


def events_to_interevents(start_date: date, end_date: date, df_events: pd.DataFrame) -> pd.DataFrame:
    '''
    Taking a dataframe of events, returning a dataframe of interevents.
    For each interevent period: start date, end date and length (days).

    Args:
        data_start (date): start date of the timeseries
        data_end (date): end date of the timeseries

    Results:
        pd.DataFrame: Dataframe with the interevent periods
    
    '''
    # Create the unique ID field
    df_events['ID'] = df_events['scenario']+df_events['Gauge']+df_events['PlanningUnit']+df_events['Code']
    unique_ID = df_events['ID'].unique()
    all_interEvents = pd.DataFrame(columns = ['scenario', 'Gauge', 'PlanningUnit', 'State', 'SWSDLName', 'Code', 'ID', 
                                                'startDate', 'endDate', 'interEventLength'])

    interEvent_pieces = [all_interEvents]

    for i, contain_values in df_events.groupby('ID', sort=False):
        # Get the new start and end dates as lists:
        event_starts = contain_values['startDate'].tolist()
        event_ends = contain_values['endDate'].tolist()
        events_date_ranges = list(zip(event_starts, event_ends))
        # Make the start date a day later and end date day earlier (interevents inclusive)
        
        inter_events_dates_range = get_inter_events_date_ranges(events_date_ranges, start_date, end_date)

        inter_starts = [x[0] for x in inter_events_dates_range]
        inter_ends = [x[1] for x in inter_events_dates_range]
        
        length = len(inter_events_dates_range)

        if length > 0:
            # Create the new dataframe:
            new_scenario = [contain_values['scenario'].iloc[0]]*length
            new_gauge = [contain_values['Gauge'].iloc[0]]*length
            new_pu = [contain_values['PlanningUnit'].iloc[0]]*length
            new_state = [contain_values['State'].iloc[0]]*length
            new_sdl = [contain_values['SWSDLName'].iloc[0]]*length
            new_ewr = [contain_values['Code'].iloc[0]]*length
            new_ID = [contain_values['ID'].iloc[0]]*length

            data = {'scenario': new_scenario, 'Gauge': new_gauge, 'PlanningUnit': new_pu, 'State': new_state, 'SWSDLName': new_sdl, 'Code': new_ewr, 'ID': new_ID, 'startDate': inter_starts, 'endDate': inter_ends}

            df_subset = pd.DataFrame(data=data)

            # Calculate the interevent length
            df_subset['interEventLength'] = pd.Series([(end - start).days + 1 for start, end in zip(inter_starts, inter_ends)], index=df_subset.index, dtype=object)

            # Remove 0 length entries (these can happen if there was an event on the first or last day of timeseries)
            df_subset = df_subset.drop(df_subset[df_subset.interEventLength == 0].index)
            
            # Add the ewr interevents onto the main dataframe:
            interEvent_pieces.append(df_subset)

    all_interEvents = pd.concat(interEvent_pieces, ignore_index=True) #instead of concatting new df_subset to all_interEvents each time, grow a list and concat once

    # Remove the ID column before returning
    all_interEvents.drop(['ID'], axis=1, inplace=True)       

    return all_interEvents 


def filter_successful_events(all_events: pd.DataFrame, ewr_table_path: str = None) -> pd.DataFrame:
    '''
    Filters out unsuccessful events, returns successful events - those meeting min spell

    Args:
        all_events (pd.DataFrame): dataframe with events

    Returns:
        pd.DataFrame: Dataframe with only successful events
    
    '''

    s = 'TEMPORARY_ID_SPLIT'

    all_events = all_events.copy()
    all_events['ID'] = all_events['scenario']+s+all_events['Gauge']+s+all_events['PlanningUnit']+s+all_events['Code']
    EWR_table = data_inputs.get_EWR_table(ewr_table_path)
    all_successfulEvents = pd.DataFrame(columns = ['scenario', 'Gauge', 'PlanningUnit', 'Code', 'waterYear', 'startDate', 'endDate', 'eventDuration', 'eventLength', 'multigauge' 'ID'])

    successful_pieces = [all_successfulEvents]
    
    # Filter out unsuccesful events
    # Iterate over the all_events dataframe
    for i, df_subset in all_events.groupby('ID', sort=False):
        gauge = i.split('TEMPORARY_ID_SPLIT')[1]
        pu = i.split('TEMPORARY_ID_SPLIT')[2]
        ewr = i.split('TEMPORARY_ID_SPLIT')[3]

        # Pull ewr minSpell value from ewr dataset
        minSpell = int(evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'MinSpell', pu_ID=False) or 0)
        # Filter out the events that fall under the minimum spell length
        df_subset = df_subset.drop(df_subset[df_subset.eventDuration < minSpell].index)
        # Append to master dataframe
        successful_pieces.append(df_subset)
    all_successfulEvents = pd.concat(successful_pieces, ignore_index=True)
    all_successfulEvents.drop(['ID', 'multigaugeID'], axis=1, inplace=True)
    return all_successfulEvents

def get_rolling_max_interEvents(df:pd.DataFrame, start_date: date, end_date: date, yearly_df: pd.DataFrame, ewr_table_path: str = None) -> pd.DataFrame:
    '''
    Determines the rolling maximum interevent period for each year.
    Args:
        df (pd.DataFrame): interevent dataframe
        start_date: Not used TODO: delete
        end_date: Not used TODO: delete
        yearly_df (pd.DataFrame): used to get list of all EWRs
        ewr_table_path: where to pull the ewr table from (local or custom)
    Results:
        pd.DataFrame: 
    
    '''

    s = 'TEMPORARY_ID_SPLIT'

    df['ID'] = df['scenario']+s+df['Gauge']+s+df['PlanningUnit']+s+df['Code']
    yearly_df['ID'] = yearly_df['scenario']+s+yearly_df['Gauge']+s+yearly_df['PlanningUnit']+s+yearly_df['Code']
    unique_ID = list(OrderedDict.fromkeys(yearly_df['ID']))
    master_dict = dict()
    unique_years = list(range(min(yearly_df['Year']),max(yearly_df['Year'])+1,1))
    # Load in ewr table to variable to access start and end dates of the ewr
    EWR_table = data_inputs.get_EWR_table(ewr_table_path)
    for unique_EWR in unique_ID:
        df_subset = df[df['ID'] == unique_EWR]
        yearly_df_subset = yearly_df[yearly_df['ID'] == unique_EWR]
        # Get ewr characteristics for current ewr
        scenario = unique_EWR.split('TEMPORARY_ID_SPLIT')[0]
        gauge = unique_EWR.split('TEMPORARY_ID_SPLIT')[1]
        pu = unique_EWR.split('TEMPORARY_ID_SPLIT')[2]
        ewr = unique_EWR.split('TEMPORARY_ID_SPLIT')[3]

        # if merged ewr skip
        if '/' in ewr:
            continue
        # skip for post processed cllmm ewrs
        cllmm_post_processed = ["CLLMM2_e", "CLLMM3_e", "CLLMM4_e","CLLMM1_e","CLLMM1S_e"]
        if any( cllmm in ewr for cllmm in cllmm_post_processed):
            continue
        
        # Construct dictionary to save results to:
        if scenario not in master_dict:
            master_dict[scenario] = {}
        if gauge not in master_dict[scenario]:
            master_dict[scenario][gauge] = {}
        if pu not in master_dict[scenario][gauge]:
            master_dict[scenario][gauge][pu] = {}
        if ewr not in master_dict[scenario][gauge][pu]:
            master_dict[scenario][gauge][pu][ewr] = evaluate_EWRs.construct_event_dict(unique_years)
        # Pull ewr start and end date from ewr dataset and clean
        EWR_info = {}
        EWR_info['start_month'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'StartMonth', pu_ID=False)
        EWR_info['end_month'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'EndMonth', pu_ID=False)
        EWR_info['start_day'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'StartDay', pu_ID=False)
        EWR_info['end_day'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'EndDay', pu_ID=False)      

        #--------------
        # for i, row in df_subset.iterrows():
        #     start = row['startDate']
        #     end = row['endDate']
        #     date_list = []
        #     current_date = copy.deepcopy(start)
        #     while current_date<=end:
        #         date_list.append(current_date)
        #         current_date += timedelta(days=1)

        #--------------
        # Iterate over the interevent periods for this ewr
        for i, row in df_subset.iterrows():
            # Get the date range:
            period = pd.period_range(row['startDate'],row['endDate'])
            # Save to pd.df for function compatibility
            dates_df = pd.DataFrame(index = period)
            # Convert year to water year using the existing function            
            period_wy = evaluate_EWRs.wateryear_daily(dates_df, EWR_info)
            # Iterate over the years:
            for YEAR in period_wy:
                master_dict[scenario][gauge][pu][ewr][YEAR].append(np.sum(period_wy<=YEAR))
        # Iterate over the water years, keep only the maximum values from each year:
        for yr, interevents in master_dict[scenario][gauge][pu][ewr].items():
            master_dict[scenario][gauge][pu][ewr].update({yr: max(interevents, default=0)})
    
    df.drop(['ID'], axis=1, inplace=True)
    yearly_df.drop(['ID'], axis=1, inplace=True)

    return master_dict

# def get_rolling_max_interEvents(df:pd.DataFrame, start_date: date, end_date: date, yearly_df: pd.DataFrame, ewr_table_path: str = None) -> pd.DataFrame:
#     '''
#     Determines the rolling maximum interevent period for each year.
#     Args:
#         df (pd.DataFrame): interevent dataframe
#         start_date: Not used TODO: delete
#         end_date: Not used TODO: delete
#         yearly_df (pd.DataFrame): used to get list of all EWRs
#         ewr_table_path: where to pull the ewr table from (local or custom)
#     Results:
#         pd.DataFrame: 
    
#     '''

#     s = 'TEMPORARY_ID_SPLIT'

#     df['ID'] = df['scenario']+s+df['Gauge']+s+df['PlanningUnit']+s+df['Code']
#     yearly_df['ID'] = yearly_df['scenario']+s+yearly_df['Gauge']+s+yearly_df['PlanningUnit']+s+yearly_df['Code']
#     unique_ID = list(OrderedDict.fromkeys(yearly_df['ID']))
#     master_dict = dict()
#     unique_years = list(range(min(yearly_df['Year']),max(yearly_df['Year'])+1,1))
#     # Load in ewr table to variable to access start and end dates of the ewr
#     EWR_table = data_inputs.get_EWR_table(ewr_table_path)
#     # Split the events by ewr once
#     interevent_groups = dict(tuple(df.groupby('ID', sort=False)))
#     no_interevents = df.iloc[0:0]
#     for unique_EWR in unique_ID:
#         df_subset = interevent_groups.get(unique_EWR, no_interevents)
#         # Get ewr characteristics for current ewr
#         scenario = unique_EWR.split('TEMPORARY_ID_SPLIT')[0]
#         gauge = unique_EWR.split('TEMPORARY_ID_SPLIT')[1]
#         pu = unique_EWR.split('TEMPORARY_ID_SPLIT')[2]
#         ewr = unique_EWR.split('TEMPORARY_ID_SPLIT')[3]

#         # if merged ewr skip
#         if '/' in ewr:
#             continue
#         # skip for post processed cllmm ewrs
#         cllmm_post_processed = ["CLLMM2_e", "CLLMM3_e", "CLLMM4_e","CLLMM1_e","CLLMM1S_e"]
#         if any( cllmm in ewr for cllmm in cllmm_post_processed):
#             continue
        
#         # Construct dictionary to save results to:
#         if scenario not in master_dict:
#             master_dict[scenario] = {}
#         if gauge not in master_dict[scenario]:
#             master_dict[scenario][gauge] = {}
#         if pu not in master_dict[scenario][gauge]:
#             master_dict[scenario][gauge][pu] = {}
#         if ewr not in master_dict[scenario][gauge][pu]:
#             master_dict[scenario][gauge][pu][ewr] = evaluate_EWRs.construct_event_dict(unique_years)
#         # Pull ewr start and end date from ewr dataset and clean
#         EWR_info = {}
#         EWR_info['start_month'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'StartMonth', pu_ID=False)
#         EWR_info['end_month'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'EndMonth', pu_ID=False)
#         EWR_info['start_day'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'StartDay', pu_ID=False)
#         EWR_info['end_day'] = evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'EndDay', pu_ID=False)      

#         #--------------
#         if (EWR_info['start_month'] <= 6) and (EWR_info['end_month'] >= 7):
#             wy_start_month = int(EWR_info['start_month'])
#         else:
#             wy_start_month = 7

#         # Iterate over the interevent periods for this ewr
#         for start, end in zip(df_subset['startDate'], df_subset['endDate']):
#             start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
#             first_water_year = start.year - 1 if start.month < wy_start_month else start.year
#             last_water_year = end.year - 1 if end.month < wy_start_month else end.year
#             for YEAR in range(first_water_year, last_water_year + 1):
#                 water_year_end = date(YEAR + 1, wy_start_month, 1) - timedelta(days=1)
#                 days_so_far = (min(end, water_year_end) - start).days + 1
#                 master_dict[scenario][gauge][pu][ewr][YEAR].append(days_so_far)
#         # Iterate over the water years, keep only the maximum values from each year:
#         for yr, interevents in master_dict[scenario][gauge][pu][ewr].items():
#             master_dict[scenario][gauge][pu][ewr].update({yr: max(interevents, default=0)})
    
#     df.drop(['ID'], axis=1, inplace=True)
#     yearly_df.drop(['ID'], axis=1, inplace=True)

#     return master_dict

def add_interevent_to_yearly_results(yearly_df: pd.DataFrame, yearly_dict:Dict) -> pd.DataFrame:
    '''
    Adds a column to the yearly results summary with the maximum rolling interevent period.

    Args:
        yearly_df (pd.DataFrame): Yearly results dataframe summary
        yearly_dict (dict): Rolling maximum annual interevent period for every ewr
    Returns:
        pd.DataFrame: Yearly results dataframe summary with the new column
    '''
    cllmm_post_processed = ["CLLMM2_e", "CLLMM3_e", "CLLMM4_e","CLLMM1_e","CLLMM1S_e"]
    values = []
    for scenario, gauge, pu, ewr, year in zip(yearly_df['scenario'], yearly_df['Gauge'], yearly_df['PlanningUnit'], yearly_df['Code'], yearly_df['Year']):
        if '/' in ewr or any(cllmm in ewr for cllmm in cllmm_post_processed):
            values.append(None)
            continue
        values.append(yearly_dict[scenario][gauge][pu][ewr][year])
    yearly_df['rollingMaxInterEvent'] = pd.Series(values, index=yearly_df.index, dtype=object)

    return yearly_df

def add_interevent_check_to_yearly_results(yearly_df: pd.DataFrame, ewr_table_path: str = None) -> pd.DataFrame:
    '''
    For each ewr, check to see if the rolling max interevent achieves the minimum requirement.

    Args:
        yearly_df (pd.DataFrame): 
    Results:
        pd.DataFrame: yearly_ewr_results dataframe with the new column
    
    '''

    yearly_df['rollingMaxInterEventAchieved'] = None

    # Load in ewr table to variable to access start and end dates of the ewr
    EWR_table = data_inputs.get_EWR_table(ewr_table_path)

    # Look up max inter-event target once per ewr
    max_interevent_targets = {}
    cllmm_post_processed = ["CLLMM2_e", "CLLMM3_e", "CLLMM4_e","CLLMM1_e","CLLMM1S_e"]
    results = []
    for gauge, pu, ewr, interevent_value in zip(yearly_df['Gauge'], yearly_df['PlanningUnit'], yearly_df['Code'], yearly_df['rollingMaxInterEvent']):
        if '/' in ewr or any(cllmm in ewr for cllmm in cllmm_post_processed):
            results.append(None)
            continue

        if (gauge, pu, ewr) not in max_interevent_targets:
            max_interevent_targets[(gauge, pu, ewr)] = int(float(evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, 'MaxInter-event', pu_ID=False) or 0)*365)
        max_interevent_target = max_interevent_targets[(gauge, pu, ewr)]

        results.append(0 if interevent_value > max_interevent_target else 1)
    yearly_df['rollingMaxInterEventAchieved'] = pd.Series(results, index=yearly_df.index, dtype=object)            
    
    return yearly_df
