from cmath import exp
# from datetime import date, timedelta
import datetime as dt
import pandas as pd
import numpy as np

from py_ewr import evaluate_EWRs, data_inputs
import pytest
from contextlib import nullcontext

def test_component_pull():
	'''
	1. Test correct value is pulled from ewr dataset
	'''
	EWR_table = data_inputs.get_EWR_table()
	gauge = '409025'
	pu = 'PU_0000253'
	ewr = 'SF1_P'
	component = 'Duration'
	assert  evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, component) == 10

def test_get_EWRs():
    EWR_table = data_inputs.get_EWR_table()

    pu = 'PU_0000283'
    gauge = '410007'
    ewr = 'SF1_P'
    components = ['StartMonth', 'EndMonth']

    # Check whether the expected key exists
    lookups = evaluate_EWRs._get_ewr_lookups(EWR_table)
    key = (gauge, ewr, pu)

    print("Key exists:", key in lookups['by_id'])

    result = evaluate_EWRs.get_EWRs(
        pu, gauge, ewr, EWR_table, components
    )

    expected = {
        'Gauge': '410007',
        'PlanningUnitID': 'PU_0000283',
        'Code': 'SF1_P',
        'StartMonth': 10,
        'EndMonth': 4
    }

    assert result == expected

def test_mask_dates():
	'''
	This testing function will also be testing the functions get_month_mask, get_day_month_mask, and get_day_month_mask
	1. Testing for no filtering (all year round ewr requirement)
	2. Testing for a month subset
	3. Testing for water year crossover ewr requirement
	4. Testing for start day and end day within same month inclusion in the ewr requirement
	5. Testing for start day and end day within different months inclusion in the ewr requirement:
	'''
	#------------ Dataframe to be passed to all testing functions here ----------#

	data = {'409102': list(range(0,3650,10)), '425012': list(range(0,3650,10))}
	index = pd.date_range(start=dt.datetime.strptime('2019-01-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-12-31', '%Y-%m-%d'))
	df = pd.DataFrame(data = data, index = index)

	#----------------------------------------------------------------------------#
	# Test 1
	EWR_info = {'StartDay': pd.NA, 'EndDay': pd.NA, 'StartMonth': 7, 'EndMonth': 6}
	masked_7to6 = set(pd.date_range(start=dt.datetime.strptime('2019-01-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-12-31', '%Y-%m-%d')))
	assert evaluate_EWRs.mask_dates(EWR_info, df) == masked_7to6
	#-----------------------------------------------------------------------
	# Test 2
	EWR_info = {'StartDay': pd.NA, 'EndDay': pd.NA, 'StartMonth': 7, 'EndMonth': 9}
	masked_7to9 = set(pd.date_range(start=dt.datetime.strptime('2019-07-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-09-30', '%Y-%m-%d')))
	assert evaluate_EWRs.mask_dates(EWR_info, df) == masked_7to9
	#-----------------------------------------------------------------------
	# Test 3
	EWR_info = {'StartDay': pd.NA, 'EndDay': pd.NA, 'StartMonth': 6, 'EndMonth': 8}
	masked_6to8 = set(pd.date_range(start=dt.datetime.strptime('2019-06-01', '%Y-%m-%d'), end= dt.datetime.strptime('2019-08-31', '%Y-%m-%d')))
	assert evaluate_EWRs.mask_dates(EWR_info, df) == masked_6to8
	#-----------------------------------------------------------------------
	# Test 4
	EWR_info = {'StartDay': 12, 'EndDay': 28, 'StartMonth': 6, 'EndMonth': 6}
	masked_612to628 = set(pd.date_range(start=dt.datetime.strptime('2019-06-12', '%Y-%m-%d'), end=dt.datetime.strptime('2019-06-28', '%Y-%m-%d')))
	assert evaluate_EWRs.mask_dates(EWR_info, df) == masked_612to628
	#-----------------------------------------------------------------------
	# Test 5
	EWR_info = {'StartDay': 12, 'EndDay': 18, 'StartMonth': 8, 'EndMonth': 9}
	masked_812to918 = set(pd.date_range(start=dt.datetime.strptime('2019-08-12', '%Y-%m-%d'), end=dt.datetime.strptime('2019-09-18', '%Y-%m-%d')))
	assert evaluate_EWRs.mask_dates(EWR_info, df) == masked_812to918


def test_wateryear_daily():
	'''
	1. Testing non standard water year part of function
	2. Testing standard water year part of function
	'''
	# Test 1
	EWR_info = {'StartDay': None, 'EndDay': None, 'StartMonth': 5, 'EndMonth': 8}
	data = {'409102': list(range(0,3650,10)), '425012': list(range(0,3650,10))}
	index = pd.date_range(start=dt.datetime.strptime('2019-01-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-12-31', '%Y-%m-%d'))
	df = pd.DataFrame(data = data, index = index)
	expected_2018 = [2018]*120
	expected_2019 = [2019]*245
	expected_array = np.array(expected_2018 + expected_2019)
	array = evaluate_EWRs.wateryear_daily(df, EWR_info)
	assert np.array_equal(array, expected_array)
	#-------------------------------------------------------
	# Test 2
	EWR_info = {'StartDay': None, 'EndDay': None, 'StartMonth': 7, 'EndMonth': 9}
	data = {'409102': list(range(0,3650,10)), '425012': list(range(0,3650,10))}
	index = pd.date_range(start=dt.datetime.strptime('2019-01-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-12-31', '%Y-%m-%d'))
	df = pd.DataFrame(data = data, index = index)
	expected_2018 = [2018]*181
	expected_2019 = [2019]*184
	expected_array = np.array(expected_2018 + expected_2019)
	array = evaluate_EWRs.wateryear_daily(df, EWR_info)
	assert np.array_equal(array, expected_array)

def test_which_wateryear():
	'''
	1. Testing for when there is an equal portion of the event falling in two water years
	2. Testing for when there is a non-equal portion of the event falling within each water year
	'''
	# Test 1
	i = 45
	event = [10]*10
	water_years = np.array([2018]*40+[2019]*10)
	water_year = evaluate_EWRs.which_water_year(i, len(event), water_years)
	assert water_year == 2019
	#----------------------------------
	# Test 2
	i = 42
	event = [10]*9
	water_years = np.array([2018]*40+[2019]*10)
	water_year = evaluate_EWRs.which_water_year(i, len(event), water_years)
	assert water_year == 2018


@pytest.mark.parametrize("event_info,min_duration,expected_year",[
	((dt.date(2012, 6, 25), dt.date(2012, 7, 6), 12, [2011, 2012]), 7, 2012),
	((dt.date(2012, 6, 24), dt.date(2012, 7, 6), 13, [2011, 2012]), 7, 2011),
	((dt.date(2012, 6, 23), dt.date(2012, 7, 6), 14, [2011, 2012]), 7, 2011),
	((dt.date(2012, 6, 23), dt.date(2012, 7, 7), 15, [2011, 2012]), 7, 2012),
],)
def test_which_year_lake_event(event_info, min_duration, expected_year):
	result = evaluate_EWRs.which_year_lake_event(event_info, min_duration)
	assert result == expected_year
        
def test_construct_event_dict():
	'''
	1. Test event dictionary with correct keys and values are returned
	'''
	water_years = [2018]*365+[2019]*365
	all_events = evaluate_EWRs.construct_event_dict(water_years)
	expected_result = {2018:[], 2019:[]}
	assert all_events == expected_result

def test_get_event_years():
	'''
	Year 1: check 1 is returned when there are 3 events with 2 required per year
	Year 2: check 0 is returned when there is 1 event with 2 required per year
	Year 3: check 1 is returned when there are 4 events with 2 required per year
	Year 4: check 0 is returned when there are 0 events with 2 required per year
	'''
	EWR_info = {'EventsPerYear': 2,'MinSpell': 5, 'Duration':5}
	events = {2012: [[5]*5, [10]*5, [20*8]], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20*8], [20*8]], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	# durations = [5,5,5,5]
	event_years = evaluate_EWRs.get_event_years(EWR_info, events, unique_water_years)
	expected_event_years = [1,0,1,0]
	assert event_years == expected_event_years


@pytest.mark.parametrize("events,unique_water_years,expected_event_years", [
					 ( 
					 {2012:[ [(dt.date(2012, 11, 1) + dt.timedelta(days=i), 0) for i in range(5)], 
                			 [(dt.date(2013, 6, 26) + dt.timedelta(days=i), 0) for i in range(10)]], 
            		  2013:[[(dt.date(2013, 11, 2) + dt.timedelta(days=i), 0) for i in range(3)], 
                  			[(dt.date(2014, 6, 26) + dt.timedelta(days=i), 0) for i in range(3)]], 
            		  2014:[[(dt.date(2014, 11, 1) + dt.timedelta(days=i), 0) for i in range(5)]], 
            		  2015:[]},
					  [2012, 2013, 2014, 2015],
					  [1,1,1,0]),
					  ]
)
def test_get_event_years_max_rolling_days(events, unique_water_years, expected_event_years):
	'''
	0: when there is evaluation of event years based on ANY duration achieved
	   then : then check achievement against max rolling days. e.g. "CF1_a"

	'''
	event_years = evaluate_EWRs.get_event_years_max_rolling_days(events, unique_water_years)
	assert event_years == expected_event_years

@pytest.mark.parametrize("events,expected_results",[
	({ 2012: [[5]*5, [10]*5, [20]*8], 
	   2013: [[50]*20],
	   2014: [[5]*5, [10]*5, [20]*8, [20]*8], 
	   2015: []},
	   [3,1,4,0]),
	({ 2015: [[5]*5, [10]*5, [20]*8], 
	   2014: [[50]*20],
	   2013: [[5]*5, [10]*5, [20]*8, [20]*8], 
	   2012: []},
	   [0,4,1,3]),
],)
def test_get_all_events(events, expected_results):
	result = evaluate_EWRs.get_all_events(events)
	assert result == expected_results

@pytest.mark.parametrize("EWR_info,events,expected_results",[
	(	{'MinSpell':6},
		{ 2012: [[5]*5, [10]*5, [20]*8], 
	   2013: [[50]*20],
	   2014: [[5]*5, [10]*5, [20]*8, [20]*8], 
	   2015: []},
	   [8,20,16,0]),
	(	{'MinSpell':6},
		{ 2015: [[5]*5, [10]*5, [20]*8], 
	   2014: [[50]*20],
	   2013: [[5]*5, [10]*5, [20]*8, [20]*8], 
	   2012: []},
	   [0,16,20,8]),
],)
def test_get_achieved_event_days(EWR_info, events, expected_results):
	result = evaluate_EWRs.get_achieved_event_days(EWR_info, events)
	assert result == expected_results


@pytest.mark.parametrize("EWR_info,events,expected_results",[
	(	{'MinSpell':6},
		{ 2012: [[5]*5, [10]*5, [20]*10, [20]*20], 
	   2013: [[50]*20],
	   2014: [[5]*5, [10]*5, [20]*8, [20]*10], 
	   2015: []},
	   [15.,20.,9.,0]),
	(	{'MinSpell':6},
		{ 2015: [[5]*5, [10]*5, [20]*10, [20]*20], 
	   2014: [[50]*20],
	   2013: [[5]*5, [10]*5, [20]*8, [20]*10], 
	   2012: []},
	   [0,9.,20.,15.]),

],)
def test_get_average_event_length_achieved(EWR_info, events, expected_results):
	result = evaluate_EWRs.get_average_event_length_achieved(EWR_info, events)
	assert result == expected_results
	

def test_get_achievements():
	'''
	1. Testing 1 event per year requirement with four unique events per year ranges
	2. Testing 2 events per year requirement with four unique events per year ranges
	'''
	EWR_info = {'EventsPerYear': 1, 'MinSpell':5, 'Duration': 5}
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	num_events = evaluate_EWRs.get_achievements(EWR_info, events, unique_water_years)
	expected_num_events = [3,1,4,0]
	assert num_events == expected_num_events
	#-------------------------------------------------
	# Test 2
	EWR_info = {'EventsPerYear': 2, 'MinSpell':5, 'Duration': 5}
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	num_events = evaluate_EWRs.get_achievements(EWR_info, events, unique_water_years)
	expected_num_events = [1,0,2,0]
	assert num_events == expected_num_events

def test_get_number_events():
	'''
	1. Testing 1 event per year requirement with four unique events per year ranges
	2. Testing 2 events per year requirement with four unique events per year ranges
	'''
	# Test 1
	EWR_info = {'EventsPerYear': 1, 'MinSpell':5, 'Duration':5}
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	num_events = evaluate_EWRs.get_number_events(EWR_info, events, unique_water_years)
	expected_num_events = [3,1,4,0]
	assert num_events == expected_num_events
	#--------------------------------------------------
	# Test 2
	EWR_info = {'EventsPerYear': 2, 'MinSpell':5, 'Duration':5}
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	num_events = evaluate_EWRs.get_number_events(EWR_info, events, unique_water_years)
	expected_num_events = [3,1,4,0]
	assert num_events == expected_num_events

def test_get_average_event_length():
	'''
	1. Test yearly average event length for test years with between 0 and 4 total events
	'''
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	average_length = evaluate_EWRs.get_average_event_length(events, unique_water_years)
	expected_average_length = [6,20,6.5,0]
	assert average_length == expected_average_length

def test_get_total_days():
	'''
	1. Test total yearly event length for test years with between 0 and 4 total events
	'''
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [[5]*5, [10]*5, [20]*8, [20]*8], 2015: []}
	unique_water_years = [2012, 2013, 2014, 2015]
	total_days = evaluate_EWRs.get_total_days(events, unique_water_years)
	expected_total_days = [18,20,26,0]
	assert total_days == expected_total_days

def test_get_max_event_days():
	'''
	1. Given events in a year test return the max event days for each year
	'''
	events = {2012: [[5]*5, [10]*5, [20]*8], 2013: [[50]*20],
					2014: [], 2015: [[5]*5,[5]*5]}
	unique_water_years = [2012, 2013, 2014, 2015]
	total_days = evaluate_EWRs.get_max_event_days(events, unique_water_years)
	expected_total_days = [8,20,0,5]
	assert total_days == expected_total_days

def test_get_data_gap():
	'''
	1. Check event gaps are accurate
	'''
	data = {'409102': list(range(0,3650,10)), '425012': list(range(0,3650,10))}
	index = pd.date_range(start=dt.datetime.strptime('2019-01-01', '%Y-%m-%d'), end=dt.datetime.strptime('2019-12-31', '%Y-%m-%d'))
	df = pd.DataFrame(data = data, index = index)
	df.iloc[0:4] = None
	df.iloc[57] = np.nan
	unique_water_years = [2018]*181+[2019]*184
	gauge = '409102'
	missing_list = evaluate_EWRs.get_data_gap(df, unique_water_years, gauge)
	expected_missing = [5,0]
	assert missing_list == expected_missing
		    	

def test_check_flow():
	'''
	1. Test flow threshold passes and event requirements just met
	2. TO-TEST: flow threshold below but event requirement passed
	3. TO-TEST: event requirements failed but there is some gap track remaining
	4. TO-TEST: flow threshold failed and event requirements not met
	'''
	# Set up inputs parameters and pass to test function
	EWR_info = {'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'WithinEventGapTolerance': 0, 'MinSpell':10}
	iteration = 50
	flow = 5
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	event_start = flow_date.date() - dt.timedelta(days=9)
	event = [(event_start + dt.timedelta(days=i), 5) for i in range(9)]
	all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50], 
					2014:[[10]*10, [15]*15, [10]*20], 2015:[]}
	gap_track = 0
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*365)
	total_event = 9
	event, all_events, gap_track, total_event = evaluate_EWRs.flow_check(EWR_info, iteration, flow, event, all_events, gap_track, water_years, total_event, flow_date)
	# Set up expected results and test
	expected_event =  [(event_start + dt.timedelta(days=i), 5) for i in range(10)]
	expected_all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50], 
							2014:[[10]*10, [15]*15, [10]*20], 2015:[]}
	expected_gap_track = 0
	expected_total_event = 10
	assert event == expected_event
	for year in all_events:
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]

	assert gap_track == expected_gap_track
	assert total_event == expected_total_event

def test_lowflow_check():
	'''
	1. Test flow passes and event requirement just met
	2. TO-TEST: flow threshold below but event requirement passed
	3. TO-TEST: flow threshold failed and event requirements failed
	'''
	# Set up variables for all tests
	EWR_info = {'FlowThresholdMin': 10, 'FlowThresholdMax': 20}
	flow = 5
	water_year = 2015
	flow_date = dt.date(2012,1,17)
	event = [(dt.date(2015, 10, 9)+dt.timedelta(days=i),5) for i in range(9)]
	iteration = 365+365+365+100
	all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50], 
					2014:[[10]*10, [15]*15, [10]*20], 2015:[]}
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*365)
	event, all_events = evaluate_EWRs.lowflow_check(EWR_info, iteration, flow, event, all_events, water_years, flow_date)
	# Set up expected output and test
	expected_event = []
	expected_all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50], 
							2014:[[10]*10, [15]*15, [10]*20], 2015:[[(dt.date(2015, 10, 9)+dt.timedelta(days=i),5) for i in range(9)]]}
	expected_no_event = 1
	expected_all_no_events = {2012:[[25], [2]], 2013:[[250]],
									2014:[[400], [2], [25]], 2015:[[450]]}
	assert event == expected_event

	for year in all_events:
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]


def test_ctf_check():
	'''
	1. flow threshold fails but event meets requirements
	2. TO-TEST: flow threshold passed
	3. TO-TEST: flow threshold failed but no event recorded
	'''
	# Set up input variables and pass to test function
	EWR_info = {'FlowThresholdMin': 0, 'FlowThresholdMax': 1}
	flow = 2
	iteration = 365+365+365+100
	event = [0]*9
	flow_date = dt.date(2012,1,17)
	all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50], 
					2014:[[10]*10, [15]*15, [10]*20], 2015:[]}

	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*365)

	event, all_events = evaluate_EWRs.ctf_check(EWR_info, iteration, flow, event, all_events, water_years, flow_date)
	# Set up expected outputs and test
	expected_event = []
	expected_all_events = {2012:[[10]*10, [15]*12], 2013:[[10]*50],
							2014:[[10]*10, [15]*15, [10]*20], 2015:[[0]*9]}
	
	assert event ==expected_event
	for year in all_events:
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]
                
@pytest.mark.parametrize("flows,expected_all_events,expected_all_no_events,dates,masked_dates",
						 [ 
				            (np.array([0]*350+[10]*15 + 
	                                   [10]*11+ [0]*354 + 
									   [0]*365 +
									   [0]*366),
							{2012: [[(dt.date(2013, 6, 16)+dt.timedelta(days=i),10) for i in range(15)]], 
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(11)]], 
								2014: [ ], 
								2015: [] },

							{2012: [[350]], 2013: [], 2014: [], 2015: [[1085]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([0]*356+[10]*9 + 
	                                   [10]*11+ [0]*354 + 
									   [0]*365 +
									   [0]*366),
							{  2012: [[(dt.date(2013, 6, 22)+dt.timedelta(days=i),10) for i in range(9)]],
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(11)]], 
								2014: [ ], 
								2015: [] },

							{2012: [], 2013: [[365]], 2014: [], 2015: [[1085]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([0]*356+[10]*9 + 
	                                   [10]*9+ [0]*356 + 
									   [0]*365 +
									   [0]*366),
							{  2012: [[(dt.date(2013, 6, 22)+dt.timedelta(days=i),10) for i in range(9)]], 
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(9)]], 
								2014: [], 
								2015: [] },

							{2012: [], 2013: [], 2014: [], 2015: [[1461]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([10]*365 + 
	                                    [10]*365 + 
									    [10]*365 +
									    [10]*366),
							{  2012:  [[(dt.date(2012, 7, 1)+dt.timedelta(days=i),10) for i in range(365)]], 
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(365)]], 
								2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i),10) for i in range(365)]], 
								2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i),10) for i in range(366)]] },

							{2012: [], 2013: [], 2014: [], 2015: []},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([10]*100 + [0]*1 + [10]*264 + 
	                                    [10]*100 + [0]*1 + [10]*264 +
									    [10]*100 + [0]*1 + [10]*264 +
									    [10]*100 + [0]*1 + [10]*265),
							{  2012:  [[(dt.date(2012, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
							            [(dt.date(2012, 10, 10)+dt.timedelta(days=i),10) for i in range(264)]], 
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
								       [(dt.date(2013, 10, 10)+dt.timedelta(days=i),10) for i in range(264)] ], 
								2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
										[(dt.date(2014, 10, 10)+dt.timedelta(days=i),10) for i in range(264)]], 
								2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
								        [(dt.date(2015, 10, 10)+dt.timedelta(days=i),10) for i in range(265)]] },

							{2012: [[1]], 2013: [[1]], 2014: [[1]], 2015: [[1]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							 (np.array([10]*100 + [0]*1 + [10]*264 + 
	                                    [10]*100 + [0]*1 + [10]*264 +
									    [10]*100 + [0]*1 + [10]*264 +
									    [10]*100 + [0]*1 + [10]*265),
							{  2012:  [[(dt.date(2012, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
							            [(dt.date(2012, 10, 10)+dt.timedelta(days=i),10) for i in range(264)]], 
								2013: [[(dt.date(2013, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
								       [(dt.date(2013, 10, 10)+dt.timedelta(days=i),10) for i in range(264)] ], 
								2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
										[(dt.date(2014, 10, 10)+dt.timedelta(days=i),10) for i in range(264)]], 
								2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i),10) for i in range(100)],
								        [(dt.date(2015, 10, 10)+dt.timedelta(days=i),10) for i in range(265)]] },

							{2012: [[1]], 2013: [[1]], 2014: [[1]], 2015: [[1]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period(),
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
							 )])
def test_flow_calc(flows,expected_all_events,expected_all_no_events,dates,masked_dates):
	"""
	Part A
	0: when event start and finish goes beyond boundary of 2 water years and there are sufficient days in both years
	   then : each year gets the part of the event as a separate event
	1: when event start and finish goes beyond boundary of 2 water years and there are sufficient days only second year
	   then : first year get no event, second year gets the part of the event as a separate event
	2: when event start and finish goes beyond boundary of 2 water years and there not sufficient days in both years and total event meets sufficient days
	   then : none of the years get the event
	3: when event start and finish goes beyond boundary of 4 water years and there are sufficient days for all years
	   then : all years get 1 event each with all days as event days
	4: when 2 events start and finish within the boundary of the water year and both meets the sufficient days, however the second event of each year finishes at the last
	 day of the year continuing into the next water year.
	   then : all years get 2 event each with all days as event days excluding the event gaps.
	5: same as 4 but using period date instead of datetime
	"""
	# testing with pandas datetime
	# Set up input data
	EWR_info = {'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'WithinEventGapTolerance': 0, 'MinSpell':10, 'Duration': 10}
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	# Set up expected output data        
	# Send inputs to test function and test
	all_events = evaluate_EWRs.flow_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]
	

	# testing with period time
	# Set up input data
	# EWR_info = {'min_flow': 5, 'max_flow': 20, 'gap_tolerance': 0, 'min_event':10, 'duration': 10}
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# # Set up expected output data        
	# expected_durations = [10]*4
	# # Send inputs to test function and test
	# all_events = evaluate_EWRs.flow_calc(EWR_info, flows, water_years, dates, masked_dates)
	# for year in all_events:
	# 		assert len(all_events[year]) == len(expected_all_events[year])
	# 		for i, event in enumerate(all_events[year]):
	# 				assert event == expected_all_events[year][i]
	# 


def test_lowflow_calc():
	'''
	1. Test functions ability to identify and save all events and event gaps for series of flows
	2. Constrain timing window and test functions ability to identify and save all events and event gaps for series of flows
	'''
	# Test 1 with pandas datetime
	# set up input data 
	EWR_info = {'FlowThresholdMin': 10, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 300, 'duration_VD': 10}
	flows = np.array([5]*295+[0]*25+[10]*45 + [0]*355+[5000]*10 + [0]*355+[10]*10 + [5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2013, 5, 17), 10), (dt.date(2013, 5, 18), 10), (dt.date(2013, 5, 19), 10), 
	(dt.date(2013, 5, 20), 10), (dt.date(2013, 5, 21), 10), (dt.date(2013, 5, 22), 10), (dt.date(2013, 5, 23), 10), 
	(dt.date(2013, 5, 24), 10), (dt.date(2013, 5, 25), 10), (dt.date(2013, 5, 26), 10), (dt.date(2013, 5, 27), 10), 
	(dt.date(2013, 5, 28), 10), (dt.date(2013, 5, 29), 10), (dt.date(2013, 5, 30), 10), (dt.date(2013, 5, 31), 10), 
	(dt.date(2013, 6, 1), 10), (dt.date(2013, 6, 2), 10), (dt.date(2013, 6, 3), 10), (dt.date(2013, 6, 4), 10), 
	(dt.date(2013, 6, 5), 10), (dt.date(2013, 6, 6), 10), (dt.date(2013, 6, 7), 10), (dt.date(2013, 6, 8), 10), 
	(dt.date(2013, 6, 9), 10), (dt.date(2013, 6, 10), 10), (dt.date(2013, 6, 11), 10), (dt.date(2013, 6, 12), 10), 
	(dt.date(2013, 6, 13), 10), (dt.date(2013, 6, 14), 10), (dt.date(2013, 6, 15), 10), (dt.date(2013, 6, 16), 10), 
	(dt.date(2013, 6, 17), 10), (dt.date(2013, 6, 18), 10), (dt.date(2013, 6, 19), 10), (dt.date(2013, 6, 20), 10), 
	(dt.date(2013, 6, 21), 10), (dt.date(2013, 6, 22), 10), (dt.date(2013, 6, 23), 10), (dt.date(2013, 6, 24), 10), 
	(dt.date(2013, 6, 25), 10), (dt.date(2013, 6, 26), 10), (dt.date(2013, 6, 27), 10), (dt.date(2013, 6, 28), 10), 
	(dt.date(2013, 6, 29), 10), (dt.date(2013, 6, 30), 10)]], 
						   2013: [], 
						   2014: [[(dt.date(2015, 6, 21), 10), (dt.date(2015, 6, 22), 10), 
	(dt.date(2015, 6, 23), 10), (dt.date(2015, 6, 24), 10), (dt.date(2015, 6, 25), 10), (dt.date(2015, 6, 26), 10), 
	(dt.date(2015, 6, 27), 10), (dt.date(2015, 6, 28), 10), (dt.date(2015, 6, 29), 10), (dt.date(2015, 6, 30), 10)]], 
						   2015: [[(dt.date(2016, 5, 16), 10), (dt.date(2016, 5, 17), 10), (dt.date(2016, 5, 18), 10), (dt.date(2016, 5, 19), 10), 
	(dt.date(2016, 5, 20), 10), (dt.date(2016, 5, 21), 10), (dt.date(2016, 5, 22), 10), (dt.date(2016, 5, 23), 10), 
	(dt.date(2016, 5, 24), 10), (dt.date(2016, 5, 25), 10), (dt.date(2016, 5, 26), 10), (dt.date(2016, 5, 27), 10), 
	(dt.date(2016, 5, 28), 10), (dt.date(2016, 5, 29), 10), (dt.date(2016, 5, 30), 10), (dt.date(2016, 5, 31), 10), 
	(dt.date(2016, 6, 1), 10), (dt.date(2016, 6, 2), 10), (dt.date(2016, 6, 3), 10), (dt.date(2016, 6, 4), 10), 
	(dt.date(2016, 6, 5), 10), (dt.date(2016, 6, 6), 10), (dt.date(2016, 6, 7), 10), (dt.date(2016, 6, 8), 10), 
	(dt.date(2016, 6, 9), 10), (dt.date(2016, 6, 10), 10), (dt.date(2016, 6, 11), 10), (dt.date(2016, 6, 12), 10), 
	(dt.date(2016, 6, 13), 10), (dt.date(2016, 6, 14), 10), (dt.date(2016, 6, 15), 10), (dt.date(2016, 6, 16), 10), 
	(dt.date(2016, 6, 17), 10), (dt.date(2016, 6, 18), 10), (dt.date(2016, 6, 19), 10), (dt.date(2016, 6, 20), 10), 
	(dt.date(2016, 6, 21), 10), (dt.date(2016, 6, 22), 10), (dt.date(2016, 6, 23), 10), (dt.date(2016, 6, 24), 10), 
	(dt.date(2016, 6, 25), 10), (dt.date(2016, 6, 26), 10), (dt.date(2016, 6, 27), 10), (dt.date(2016, 6, 28), 10), 
	(dt.date(2016, 6, 29), 10), (dt.date(2016, 6, 30), 10)]]}
	expected_all_no_events = {2012: [[320]], 2013: [], 2014: [[720]], 2015: [[320]]}
	# Send inputs to test function and test
	all_events = evaluate_EWRs.lowflow_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]             

	#------------------------------------------------
	# Test 2 with pandas datetime
	# Set up input data
	EWR_info = {'FlowThresholdMin': 10, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 10, 
					'duration_VD': 5, 'StartMonth': 7, 'EndMonth': 12, 'StartDay': None, 'EndDay': None}
	flows = np.array([10]*5+[0]*35+[5]*5+[0]*295+[0]*25 + [0]*355+[5]*10 + [10]*10+[0]*355 + [5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = masked_dates[((masked_dates.month >= 7) & (masked_dates.month <= 12))] # Just want the dates in the date range
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2012, 7, 1), 10), (dt.date(2012, 7, 2), 10), (dt.date(2012, 7, 3), 10), 
	(dt.date(2012, 7, 4), 10), (dt.date(2012, 7, 5), 10)]], 2013: [], 2014: [[(dt.date(2014, 7, 1), 10), 
	(dt.date(2014, 7, 2), 10), (dt.date(2014, 7, 3), 10), (dt.date(2014, 7, 4), 10), (dt.date(2014, 7, 5), 10), 
	(dt.date(2014, 7, 6), 10), (dt.date(2014, 7, 7), 10), (dt.date(2014, 7, 8), 10), (dt.date(2014, 7, 9), 10), 
	(dt.date(2014, 7, 10), 10)]], 2015: []}
	# Send to test function and test
	all_events = evaluate_EWRs.lowflow_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]
	#------------------------------------------------
	# Test 1 with period time
	# set up input data 
	EWR_info = {'FlowThresholdMin': 10, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 300, 'duration_VD': 10}
	flows = np.array([5]*295+[0]*25+[10]*45 + [0]*355+[5000]*10 + [0]*355+[10]*10 + [5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2013, 5, 17), 10), (dt.date(2013, 5, 18), 10), (dt.date(2013, 5, 19), 10), 
	(dt.date(2013, 5, 20), 10), (dt.date(2013, 5, 21), 10), (dt.date(2013, 5, 22), 10), (dt.date(2013, 5, 23), 10), 
	(dt.date(2013, 5, 24), 10), (dt.date(2013, 5, 25), 10), (dt.date(2013, 5, 26), 10), (dt.date(2013, 5, 27), 10), 
	(dt.date(2013, 5, 28), 10), (dt.date(2013, 5, 29), 10), (dt.date(2013, 5, 30), 10), (dt.date(2013, 5, 31), 10), 
	(dt.date(2013, 6, 1), 10), (dt.date(2013, 6, 2), 10), (dt.date(2013, 6, 3), 10), (dt.date(2013, 6, 4), 10), 
	(dt.date(2013, 6, 5), 10), (dt.date(2013, 6, 6), 10), (dt.date(2013, 6, 7), 10), (dt.date(2013, 6, 8), 10), 
	(dt.date(2013, 6, 9), 10), (dt.date(2013, 6, 10), 10), (dt.date(2013, 6, 11), 10), (dt.date(2013, 6, 12), 10), 
	(dt.date(2013, 6, 13), 10), (dt.date(2013, 6, 14), 10), (dt.date(2013, 6, 15), 10), (dt.date(2013, 6, 16), 10), 
	(dt.date(2013, 6, 17), 10), (dt.date(2013, 6, 18), 10), (dt.date(2013, 6, 19), 10), (dt.date(2013, 6, 20), 10), 
	(dt.date(2013, 6, 21), 10), (dt.date(2013, 6, 22), 10), (dt.date(2013, 6, 23), 10), (dt.date(2013, 6, 24), 10), 
	(dt.date(2013, 6, 25), 10), (dt.date(2013, 6, 26), 10), (dt.date(2013, 6, 27), 10), (dt.date(2013, 6, 28), 10), 
	(dt.date(2013, 6, 29), 10), (dt.date(2013, 6, 30), 10)]], 
						   2013: [], 
						   2014: [[(dt.date(2015, 6, 21), 10), (dt.date(2015, 6, 22), 10), 
	(dt.date(2015, 6, 23), 10), (dt.date(2015, 6, 24), 10), (dt.date(2015, 6, 25), 10), (dt.date(2015, 6, 26), 10), 
	(dt.date(2015, 6, 27), 10), (dt.date(2015, 6, 28), 10), (dt.date(2015, 6, 29), 10), (dt.date(2015, 6, 30), 10)]], 
						   2015: [[(dt.date(2016, 5, 16), 10), (dt.date(2016, 5, 17), 10), (dt.date(2016, 5, 18), 10), (dt.date(2016, 5, 19), 10), 
	(dt.date(2016, 5, 20), 10), (dt.date(2016, 5, 21), 10), (dt.date(2016, 5, 22), 10), (dt.date(2016, 5, 23), 10), 
	(dt.date(2016, 5, 24), 10), (dt.date(2016, 5, 25), 10), (dt.date(2016, 5, 26), 10), (dt.date(2016, 5, 27), 10), 
	(dt.date(2016, 5, 28), 10), (dt.date(2016, 5, 29), 10), (dt.date(2016, 5, 30), 10), (dt.date(2016, 5, 31), 10), 
	(dt.date(2016, 6, 1), 10), (dt.date(2016, 6, 2), 10), (dt.date(2016, 6, 3), 10), (dt.date(2016, 6, 4), 10), 
	(dt.date(2016, 6, 5), 10), (dt.date(2016, 6, 6), 10), (dt.date(2016, 6, 7), 10), (dt.date(2016, 6, 8), 10), 
	(dt.date(2016, 6, 9), 10), (dt.date(2016, 6, 10), 10), (dt.date(2016, 6, 11), 10), (dt.date(2016, 6, 12), 10), 
	(dt.date(2016, 6, 13), 10), (dt.date(2016, 6, 14), 10), (dt.date(2016, 6, 15), 10), (dt.date(2016, 6, 16), 10), 
	(dt.date(2016, 6, 17), 10), (dt.date(2016, 6, 18), 10), (dt.date(2016, 6, 19), 10), (dt.date(2016, 6, 20), 10), 
	(dt.date(2016, 6, 21), 10), (dt.date(2016, 6, 22), 10), (dt.date(2016, 6, 23), 10), (dt.date(2016, 6, 24), 10), 
	(dt.date(2016, 6, 25), 10), (dt.date(2016, 6, 26), 10), (dt.date(2016, 6, 27), 10), (dt.date(2016, 6, 28), 10), 
	(dt.date(2016, 6, 29), 10), (dt.date(2016, 6, 30), 10)]]}
	expected_all_no_events = {2012: [[320]], 2013: [], 2014: [[720]], 2015: [[320]]}
	# Send inputs to test function and test
	all_events = evaluate_EWRs.lowflow_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]             

	#------------------------------------------------
	# Test 2 with period time
	# Set up input data
	EWR_info = {'FlowThresholdMin': 10, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 10, 
					'duration_VD': 5, 'StartMonth': 7, 'EndMonth': 12, 'StartDay': None, 'EndDay': None}
	flows = np.array([10]*5+[0]*35+[5]*5+[0]*295+[0]*25 + [0]*355+[5]*10 + [10]*10+[0]*355 + [5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = masked_dates[((masked_dates.month >= 7) & (masked_dates.month <= 12))] # Just want the dates in the date range
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2012, 7, 1), 10), (dt.date(2012, 7, 2), 10), (dt.date(2012, 7, 3), 10), 
	(dt.date(2012, 7, 4), 10), (dt.date(2012, 7, 5), 10)]], 2013: [], 2014: [[(dt.date(2014, 7, 1), 10), 
	(dt.date(2014, 7, 2), 10), (dt.date(2014, 7, 3), 10), (dt.date(2014, 7, 4), 10), (dt.date(2014, 7, 5), 10), 
	(dt.date(2014, 7, 6), 10), (dt.date(2014, 7, 7), 10), (dt.date(2014, 7, 8), 10), (dt.date(2014, 7, 9), 10), 
	(dt.date(2014, 7, 10), 10)]], 2015: []}
	# Send to test function and test
	all_events = evaluate_EWRs.lowflow_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]


def test_ctf_calc():          
	'''
	1. Test functions ability to identify and save all events and event gaps for series of flows, 
			ensuring events are cut off at the end of the water year even though dates are not constrained
	2. Constrain timing window and test functions ability to identify and save all events and event gaps for series of flows
	'''
	# Test 1 with pandas datetime
	# Set up input data
	EWR_info = {'FlowThresholdMin': 0, 'FlowThresholdMax': 1, 'MinSpell':5, 'Duration': 20, 'duration_VD': 10}
	flows = np.array([5]*295+[0]*25+[10]*45 + [20]*355+[5000]*5+[0]*5 + [0]*355+[10]*10 + [1]*295+[20]*25+[0]*45+[0]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2013, 4, 22)+dt.timedelta(days=i), 0) for i in range(25)]],
	  					   2013: [[(dt.date(2014, 6, 26)+dt.timedelta(days=i), 0) for i in range(5)]], 
						   2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i), 0) for i in range(355)]],
						   2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i), 1) for i in range(295)], 
						   [(dt.date(2016, 5, 16)+dt.timedelta(days=i), 0) for i in range(46)]]}
	# Send to test function and then test
	all_events = evaluate_EWRs.ctf_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]

	#--------------------------------------------------
	# Test 2 with pandas datetime
	# Set up input data
	EWR_info = {'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 10,
					'duration_VD': 5, 'StartMonth': 7, 'EndMonth': 12, 'StartDay': None, 'EndDay': None}
	flows = np.array([10]*5+[0]*35+[5]*5+[0]*295+[0]*25 + 
	[0]*355+[5]*10 + 
	[10]*10+[0]*355 +
	[5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = masked_dates[((masked_dates.month >= 7) & (masked_dates.month <= 12))] # Just want the dates in the date range
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2012, 7, 1)+dt.timedelta(days=i), 10) for i in range(5)],
	[(dt.date(2012, 8, 10)+dt.timedelta(days=i), 5) for i in range(5)]], 
	2013: [], 
	2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i), 10) for i in range(10)]], 
	2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i), 5) for i in range(184)]] 
	}
	# Send to test function and then test
	all_events  = evaluate_EWRs.ctf_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) ==len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]
	#---------------------------------------------------
	# Test 1 with period time
	# Set up input data
	EWR_info = {'FlowThresholdMin': 0, 'FlowThresholdMax': 1, 'MinSpell':5, 'Duration': 20, 'duration_VD': 10}
	flows = np.array([5]*295+[0]*25+[10]*45 + [20]*355+[5000]*5+[0]*5 + [0]*355+[10]*10 + [1]*295+[20]*25+[0]*45+[0]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2013, 4, 22)+dt.timedelta(days=i), 0) for i in range(25)]],
	  					   2013: [[(dt.date(2014, 6, 26)+dt.timedelta(days=i), 0) for i in range(5)]], 
						   2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i), 0) for i in range(355)]],
						   2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i), 1) for i in range(295)], 
						   [(dt.date(2016, 5, 16)+dt.timedelta(days=i), 0) for i in range(46)]]}
	# Send to test function and then test
	all_events  = evaluate_EWRs.ctf_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]

	#--------------------------------------------------
	# Test 2 with period time
	# Set up input data
	EWR_info = {'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'MinSpell':1, 'Duration': 10,
					'duration_VD': 5, 'StartMonth': 7, 'EndMonth': 12, 'StartDay': None, 'EndDay': None}
	flows = np.array([10]*5+[0]*35+[5]*5+[0]*295+[0]*25 + 
	[0]*355+[5]*10 + 
	[10]*10+[0]*355 +
	[5]*295+[0]*25+[10]*45+[10]*1)
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	masked_dates = masked_dates[((masked_dates.month >= 7) & (masked_dates.month <= 12))] # Just want the dates in the date range
	# Set up expected output data
	expected_all_events = {2012: [[(dt.date(2012, 7, 1)+dt.timedelta(days=i), 10) for i in range(5)],
	[(dt.date(2012, 8, 10)+dt.timedelta(days=i), 5) for i in range(5)]], 
	2013: [], 
	2014: [[(dt.date(2014, 7, 1)+dt.timedelta(days=i), 10) for i in range(10)]], 
	2015: [[(dt.date(2015, 7, 1)+dt.timedelta(days=i), 5) for i in range(184)]] 
	}
	# Send to test function and then test
	all_events  = evaluate_EWRs.ctf_calc(EWR_info, flows, water_years, dates, masked_dates)
	for year in all_events:
			assert len(all_events[year]) ==len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]


@pytest.mark.parametrize("flows,expected_all_events,expected_all_no_events,dates", [
					 (np.array([20]*350 + [0]*15 +
					 [0]*10 + [20]*355+ 
					 [20]*365+ 
					 [20]*366), 
					 {2012: [], 
						   2013: [[(dt.date(2013, 6, 16)+dt.timedelta(days=i), 0) for i in range(25)]], 
						   2014: [], 
						   2015: []},
					  {2012: [[350]], 2013: [], 2014: [], 2015: [[1086]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
					  (np.array([20]*355 + [0]*10 +
					 [0]*15 + [20]*350+ 
					 [20]*365+ 
					 [20]*366), 
					 {2012: [], 
						   2013: [[(dt.date(2013, 6, 21)+dt.timedelta(days=i), 0) for i in range(25)]], 
						   2014: [], 
						   2015: []},
					  {2012: [[355]], 2013: [], 2014: [], 2015: [[1081]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
					  (np.array([20]*355 + [0]*10 +
					 [0]*365+ 
					 [0]*15 + [20]*350+ 
					 [20]*366), 
					 {2012: [], 
						   2013: [], 
						   2014: [[(dt.date(2013, 6, 21)+dt.timedelta(days=i), 0) for i in range(390)]],
						   2015: []},
					  {2012: [[355]], 2013: [], 2014: [], 2015: [[716]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
					  (np.array([20]*340 + [0]*21 + [20]*4 +
					 [20]*365+ 
					 [20]*365+
					 [20]*366), 
					 {2012: [[(dt.date(2013, 6, 6)+dt.timedelta(days=i), 0) for i in range(21)]], 
						   2013: [], 
						   2014: [],
						   2015: []},
					  {2012: [[340]], 2013: [], 2014: [], 2015: [[1100]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
					  (np.array([20]*345 + [0]*20 +
					 [0]*1 + [20]*364+ 
					 [20]*365+ 
					 [20]*366), 
					 {2012: [], 
						   2013: [[(dt.date(2013, 6, 11)+dt.timedelta(days=i), 0) for i in range(21)]], 
						   2014: [], 
						   2015: []},
					  {2012: [[345]], 2013: [], 2014: [], 2015: [[1095]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
					  ),
					  (np.array([20]*344 + [0]*21 +
					 [20]*365+ 
					 [20]*365+ 
					 [20]*366), 
					 {2012: [[(dt.date(2013, 6, 10)+dt.timedelta(days=i), 0) for i in range(21)]], 
						   2013: [], 
						   2014: [], 
						   2015: []},
					  {2012: [[344]], 2013: [], 2014: [], 2015: [[1096]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
					  ),	
					  (np.array([20]*344 + [0]*21 +
					 [20]*365+ 
					 [20]*365+ 
					 [20]*366), 
					 {2012: [[(dt.date(2013, 6, 10)+dt.timedelta(days=i), 0) for i in range(21)]], 
						   2013: [], 
						   2014: [], 
						   2015: []},
					  {2012: [[344]], 2013: [], 2014: [], 2015: [[1096]]},
					  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
					  ),		   
														])
def test_ctf_calc_anytime(flows, expected_all_events, expected_all_no_events, dates):
	'''
	1. Test functions ability to identify and save all events and event gaps for series of flows, 
	ensure events overlapping water year edges are registered AT THE YEAR it ends

	0: when event start and finish goes beyond boundary of 2 water years more days on the first year
	   then : whole event gets allocated to year it ends i.e. SECOND
	1: when event start and finish goes beyond boundary of 2 water years more days on the second year
	   then : whole event gets allocated to year it ends i.e. SECOND
	2: when event start and finish goes beyond boundary of 3 water years
	   then : whole event gets allocated to year it ends i.e. THIRD
	3: when event start and finish same water year
	   then : whole event gets allocated to year it ends 
	4: when event start and finish goes beyond boundary of 2 water years and finish first day of second year
	   then : whole event gets allocated to year it ends i.e. SECOND
	5: when event start and finish same water year and finished on the last day of the water year 30/June
	   then : whole event gets allocated to year it ends i.e. FIRST
	6: Same as 5 but using period date instead of pandas datetime
	'''
	# Tests with pandas datetime
	EWR_info = {'FlowThresholdMin': 0, 'FlowThresholdMax': 1, 'MinSpell':5, 'Duration': 20, 'duration_VD': 10}
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	# Send to test function and then test
	all_events = evaluate_EWRs.ctf_calc_anytime(EWR_info, flows, water_years, dates)
	for year in all_events:
			assert len(all_events[year]) == len(expected_all_events[year])
			for i, event in enumerate(all_events[year]):
					assert event == expected_all_events[year][i]
	#-----------------------------
	# Tests with period time
	# Set up input data
	# EWR_info = {'min_flow': 0, 'max_flow': 1, 'min_event':5, 'duration': 20, 'duration_VD': 10}
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# # Send to test function and then test
	# all_events = evaluate_EWRs.ctf_calc_anytime(EWR_info, flows, water_years, dates)
	# for year in all_events:
	# 		assert len(all_events[year]) == len(expected_all_events[year])
	# 		for i, event in enumerate(all_events[year]):
	# 				assert event == expected_all_events[year][i]


@pytest.mark.parametrize("flows,expected_all_events,expected_all_no_events,dates",
						 [ 
							 (np.array([0]*350+[10]*15 + 
	                                   [10]*11+ [0]*354 + 
									   [0]*365 +
									   [0]*366),
							{2012: [[(dt.date(2013, 6, 16)+dt.timedelta(days=i),10) for i in range(15+11)]], 
								2013: [], 
								2014: [ ], 
								2015: [] },

							{2012: [[350]], 2013: [], 2014: [], 2015: [[1085]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([0]*344+[10]*21 + 
	                                   [10]*28+ [0]*337 + 
									   [0]*365 +
									   [0]*366),
							{2012: [], 
								2013: [[(dt.date(2013, 6, 10) + dt.timedelta(days=i), 10) for i in range(21+28)]], 
								2014: [], 
								2015: [] },

							{2012: [[344]], 2013: [], 2014: [], 2015: [[1068]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([0]*344+[10]*21 + 
	                                   [10]*21+ [0]*344 + 
									   [0]*365 +
									   [0]*366),
							{2012: [], 
								2013: [[(dt.date(2013, 6, 10) + dt.timedelta(days=i), 10) for i in range(21+21)]], 
								2014: [], 
								2015: [] },

							{2012: [[344]], 2013: [], 2014: [], 2015: [[1075]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
							 ),
							  (np.array([0]*344+[10]*21 + 
	                                   [10]*21+ [0]*344 + 
									   [0]*365 +
									   [0]*366),
							{2012: [], 
								2013: [[(dt.date(2013, 6, 10) + dt.timedelta(days=i), 10) for i in range(21+21)]], 
								2014: [], 
								2015: [] },

							{2012: [[344]], 2013: [], 2014: [], 2015: [[1075]]},
							pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
							 )							 
							 ]
							 )        
def test_flow_calc_anytime(flows, expected_all_events, expected_all_no_events, dates):
	"""
	0: when event start and finish goes beyond boundary of 2 water years and there are more days in the first year
	   then : whole event gets allocated to FIRST year
	1: when event start and finish goes beyond boundary of 2 water years and there are more days in the second year
	   then : whole event gets allocated to SECOND year
	2: when event start and finish goes beyond boundary of 2 water years and there are same number of days in both years
	   then : whole event gets allocated to SECOND year
	3: Same as 2 but using period date instead of pandas datetime
	"""
	# Tests with pandas datetime
	# Set up input data
	EWR_info = {'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'WithinEventGapTolerance': 0, 'MinSpell':10, 'Duration': 10}
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# Set up expected output data
	# Send to test function and then test
	# dates = 1
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	all_events = evaluate_EWRs.flow_calc_anytime(EWR_info, flows, water_years, dates)

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]
	
	#-------------------------------------
	# # Tests with period time
	# # Set up input data
	# EWR_info = {'min_flow': 5, 'max_flow': 20, 'gap_tolerance': 0, 'min_event':10, 'duration': 10}
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# # # Set up expected output data
	# # # Send to test function and then test
	# dates = 1
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# all_events = evaluate_EWRs.flow_calc_anytime(EWR_info, flows, water_years, dates)

	# # for year in all_events:
	# # 	for i, event in enumerate(all_events[year]):
	# # 		assert event == expected_all_events[year][i]
	# #  

@pytest.mark.parametrize(
    "date, expected_date",
    [
        (pd.Timestamp("2020-01-01"), dt.date(2020, 1, 1)),
        (pd.Period("2020-01-01"), dt.date(2020, 1, 1)),
        ("2020-01-01", dt.date(2020, 1, 1)),
        (dt.date(2020, 1, 1), dt.date(2020, 1, 1)),
        (pd.Period("0123-01-01"), dt.date(123, 1, 1)),
        (pd.Period("0012-01-01"), dt.date(12, 1, 1)),
        (pd.Period("0001-01-01"), dt.date(1, 1, 1)),
    ],
    ids=[
        "pd.Timestamp",
        "pd.Period",
        "string",
        "dt.date",
        "year_123",
        "year_12",
        "year_1",
    ]
)

def test_get_index_date(date, expected_date):
    result = evaluate_EWRs.get_index_date(date)

    assert result == expected_date


# def test_get_index_date(datetime_date, stamp_date):#period_date
# 	"""
# 	1. successful conversion of ten thousand year date column into index
# 	2. successful conversion of other date coluumns into index

# 	for each one check dtype, and length of the datetime index
# 	"""
# 	#TODO: replicate this again with the period date



# 	assert evaluate_EWRs.get_index_date(datetime_date) == evaluate_EWRs.get_index_date(stamp_date)


@pytest.mark.parametrize("EWR_info,flows,expected_all_events,expected_all_no_events,dates,masked_dates",[
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{2012: [[(dt.date(2012, 7, 6), 120),
			(dt.date(2012, 7, 7), 140),
			(dt.date(2012, 7, 8), 160),
			(dt.date(2012, 7, 9), 180),
			(dt.date(2012, 7, 10), 200),
			(dt.date(2012, 7, 11), 180),
			(dt.date(2012, 7, 12), 160),
			(dt.date(2012, 7, 13), 140),
			(dt.date(2012, 7, 14), 120)]],
		2013: [],
		2014: [],
		2015: []},
	{2012: [[5]], 2013: [], 2014: [], 2015: [[1447]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
 ( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array( [0]*345 +[20]*20  + 
                 [20]*10 + [0]*355 + 
                    [0]*365 + 
                    [0]*366),
	  {2012: [[(dt.date(2013, 6, 16), 120),
    (dt.date(2013, 6, 17), 140),
    (dt.date(2013, 6, 18), 160),
    (dt.date(2013, 6, 19), 180),
    (dt.date(2013, 6, 20), 200),
    (dt.date(2013, 6, 21), 200),
    (dt.date(2013, 6, 22), 200),
    (dt.date(2013, 6, 23), 200),
    (dt.date(2013, 6, 24), 200),
    (dt.date(2013, 6, 25), 200),
    (dt.date(2013, 6, 26), 200),
    (dt.date(2013, 6, 27), 200),
    (dt.date(2013, 6, 28), 200),
    (dt.date(2013, 6, 29), 200),
    (dt.date(2013, 6, 30), 200)]],
  2013: [[(dt.date(2013, 7, 6), 120),
    (dt.date(2013, 7, 7), 140),
    (dt.date(2013, 7, 8), 160),
    (dt.date(2013, 7, 9), 180),
    (dt.date(2013, 7, 10), 200),
    (dt.date(2013, 7, 11), 180),
    (dt.date(2013, 7, 12), 160),
    (dt.date(2013, 7, 13), 140),
    (dt.date(2013, 7, 14), 120)]],
	2014: [],
	2015: []},
	{2012: [[350]], 2013: [[5]], 2014: [], 2015: [[1082]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
 ( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array( [0]*345 +[20]*20  + 
                 [20]*10 + [0]*355 + 
                    [0]*365 + 
                    [0]*366),
	  {2012: [[(dt.date(2013, 6, 16), 120),
    (dt.date(2013, 6, 17), 140),
    (dt.date(2013, 6, 18), 160),
    (dt.date(2013, 6, 19), 180),
    (dt.date(2013, 6, 20), 200),
    (dt.date(2013, 6, 21), 200),
    (dt.date(2013, 6, 22), 200),
    (dt.date(2013, 6, 23), 200),
    (dt.date(2013, 6, 24), 200),
    (dt.date(2013, 6, 25), 200),
    (dt.date(2013, 6, 26), 200),
    (dt.date(2013, 6, 27), 200),
    (dt.date(2013, 6, 28), 200),
    (dt.date(2013, 6, 29), 200),
    (dt.date(2013, 6, 30), 200)]],
  2013: [[(dt.date(2013, 7, 6), 120),
    (dt.date(2013, 7, 7), 140),
    (dt.date(2013, 7, 8), 160),
    (dt.date(2013, 7, 9), 180),
    (dt.date(2013, 7, 10), 200),
    (dt.date(2013, 7, 11), 180),
    (dt.date(2013, 7, 12), 160),
    (dt.date(2013, 7, 13), 140),
    (dt.date(2013, 7, 14), 120)]],
	2014: [],
	2015: []},
	{2012: [[350]], 2013: [[5]], 2014: [], 2015: [[1082]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period(),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	),
],
)
def test_cumulative_calc(EWR_info, flows, expected_all_events, expected_all_no_events, dates, masked_dates):
	"""
	1. 
	2. 
	3. Same as 2 but using period time instead of pandas datetime
	"""
	# Tests with pandas datetime
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	all_events = evaluate_EWRs.cumulative_calc(EWR_info, flows, water_years, dates, masked_dates)

	assert all_events == expected_all_events
	# #-----------------------
	# # Tests with period time
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# all_events = evaluate_EWRs.cumulative_calc(EWR_info, flows, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info,flows,expected_all_events,dates,masked_dates",[
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{2012: [[(dt.date(2012, 7, 6), 120),
			(dt.date(2012, 7, 7), 140),
			(dt.date(2012, 7, 8), 160),
			(dt.date(2012, 7, 9), 180),
			(dt.date(2012, 7, 10), 200),
			(dt.date(2012, 7, 11), 180),
			(dt.date(2012, 7, 12), 160),
			(dt.date(2012, 7, 13), 140),
			(dt.date(2012, 7, 14), 120)]],
		2013: [],
		2014: [],
		2015: []},
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
		),
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array([10]*20+[0]*345   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
		),

	( {'VolumeThreshold': 120, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0},
	   np.array(   [0]*358+[20]*7 + 
                    [20]*3 +[0]*360 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [[(dt.date(2013, 6, 29), 120),
			(dt.date(2013, 6, 30), 140),
			(dt.date(2013, 7, 1), 160),
			(dt.date(2013, 7, 2), 180),
			(dt.date(2013, 7, 3), 200),
			(dt.date(2013, 7, 4), 180),
			(dt.date(2013, 7, 5), 160),
			(dt.date(2013, 7, 6), 140),
			(dt.date(2013, 7, 7), 120)]],
		2014: [],
		2015: []},
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
		),
],)
def test_cumulative_calc_qld(EWR_info, flows, expected_all_events, dates, masked_dates):
	""" 1. reaches volume from day 6 to day 14 of the flows within the accumulation period and records the event
	    2. reaches volume from day beyond accumulation period and does not record the event
	    3. record a volume event across year boundary and does not split the event
		4. Same as test 3 but with period time
	"""
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	all_events  = evaluate_EWRs.cumulative_calc_qld(EWR_info, flows, water_years, dates, masked_dates)

	assert all_events == expected_all_events

	
@pytest.mark.parametrize("EWR_info,iteration,flows,event,all_events,all_no_events,expected_all_events,expected_event,dates",
[
	({'VolumeThreshold': 100, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i),120) for i in range(1)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'VolumeThreshold': 100, 'FlowThresholdMin': 25, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),	 
	({'VolumeThreshold': 100, 'FlowThresholdMin': 25, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),	
],)
def test_volume_check(EWR_info,iteration,flows,event,all_events,all_no_events,expected_all_events,expected_event,dates):
	"""
	1.
	2.
	3. Same as test 2 but with period time
	"""
	flow = 20
	roller = 5
	max_roller = EWR_info['AccumulationPeriod']
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	total_event = 9
	gap_track = 0
	event, all_events,  gap_track, total_event, roller = evaluate_EWRs.volume_check(EWR_info, iteration, flow, event,
	 all_events, gap_track, water_years, total_event, flow_date, roller, max_roller, flows)

	assert event == expected_event
	assert expected_all_events != None


@pytest.mark.parametrize("EWR_info,iteration,flows,event,all_events,all_no_events,expected_all_events,expected_event,dates",
[
	({'VolumeThreshold': 100, 'FlowThresholdMin': 0, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i),120) for i in range(1)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'VolumeThreshold': 130, 'FlowThresholdMin': 25, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),	
	({'VolumeThreshold': 130, 'FlowThresholdMin': 25, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':10, 'EndMonth':4 ,'WithinEventGapTolerance':0},
     5,	
	 np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),	 
],)
def test_volume_check_qld(EWR_info,iteration,flows,event,all_events,all_no_events,expected_all_events,expected_event,dates):
	"""
	1. achieve volume and record the event on iteration 5.
	2. do not achieve volume and do not record the event on iteration 5.
	3. do not achieve volume and do not record the event on iteration 5 with period time.
	"""
	roller = 5
	max_roller = EWR_info['AccumulationPeriod']
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	total_event = 0
	event, all_events,  total_event, roller = evaluate_EWRs.volume_check_qld(EWR_info, iteration, event,
	 all_events, water_years, total_event, flow_date, roller, max_roller, flows)

	assert event == expected_event
	assert expected_all_events != None
																						

@pytest.mark.parametrize("roller,flow_date,EWR_info,expected_roller",[
	(0,dt.date(2000,1,1),{'StartMonth': 10},0),
	(5,dt.date(2000,1,1),{'StartMonth': 10},5),
	(5,dt.date(2000,7,1),{'StartMonth': 7},0),
	(5,dt.date(2000,10,1),{'StartMonth': 10},0),
],)
def test_check_roller_reset_points(roller, flow_date, EWR_info,expected_roller):
	#TODO add period time
	result = evaluate_EWRs.check_roller_reset_points(roller, flow_date, EWR_info)
	assert result == expected_roller

@pytest.mark.parametrize("events,unique_water_years,expected_max_vols", [
					 ( 
					 {2012:[ [(dt.date(2012, 11, 1) + dt.timedelta(days=i), 5) for i in range(5)], 
                			 [(dt.date(2013, 6, 26) + dt.timedelta(days=i), 10) for i in range(10)]], 
            		  2013:[[(dt.date(2013, 11, 2) + dt.timedelta(days=i), 3) for i in range(3)], 
                  			[(dt.date(2014, 6, 26) + dt.timedelta(days=i), 3) for i in range(3)]], 
            		  2014:[[(dt.date(2014, 11, 1) + dt.timedelta(days=i), 5) for i in range(5)]], 
            		  2015:[]},
					  [2012, 2013, 2014, 2015],
					  [10,3,5,0]),
					  ]
)
def test_get_max_volume(events,unique_water_years,expected_max_vols):
	#TODO add period time test
	max_vols = evaluate_EWRs.get_max_volume(events,unique_water_years)
	assert max_vols == expected_max_vols


@pytest.mark.parametrize("events,unique_water_years,expected_years_achieved", [
					 ( 
					 {2012:[ [(dt.date(2012, 11, 1) + dt.timedelta(days=i), 5) for i in range(5)], 
                			 [(dt.date(2013, 6, 26) + dt.timedelta(days=i), 10) for i in range(10)]], 
            		  2013:[[(dt.date(2013, 11, 2) + dt.timedelta(days=i), 3) for i in range(3)], 
                  			[(dt.date(2014, 6, 26) + dt.timedelta(days=i), 3) for i in range(3)]], 
            		  2014:[[(dt.date(2014, 11, 1) + dt.timedelta(days=i), 5) for i in range(5)]], 
            		  2015:[]},
					  [2012, 2013, 2014, 2015],
					  [1,1,1,0]),
					  ]
)
def test_get_event_years_volume_achieved(events,unique_water_years,expected_years_achieved):
	# TODO add period time test
	max_vols = evaluate_EWRs.get_event_years_volume_achieved(events,unique_water_years)
	assert max_vols == expected_years_achieved


@pytest.mark.parametrize("all_no_events,unique_water_years,expected_result",[
	({2012: [[92], [75]],
	2013: [[112], [59]],
	2014: [[187]],
	2015: []},
	[2012, 2013, 2014, 2015],
	[92,112,187,0])
])
def test_get_max_inter_event_days(all_no_events,unique_water_years,expected_result):
	result = evaluate_EWRs.get_max_inter_event_days(all_no_events,unique_water_years)
	assert result == expected_result


@pytest.mark.parametrize("EWR_info,no_events,unique_water_years,expected_results",[
		({'MaxInter-event':0.5},
			
		{2012: [[92], [75]],
		2013: [[112], [59]],
		2014: [[187]],
		2015: []},
		[2012, 2013, 2014, 2015],
		[1,1,0,1])
])
def test_get_event_max_inter_event_achieved(EWR_info,no_events,unique_water_years,expected_results):
	result = evaluate_EWRs.get_event_max_inter_event_achieved(EWR_info,no_events,unique_water_years)
	assert result == expected_results

@pytest.mark.parametrize("gauge,ewr,pu,expected_result",[
	("421004", "CF" , "PU_0000129", nullcontext(False)),
	("421090", "CF" , "PU_0000130", nullcontext(True)),
	("11111", "XX" , "DD", pytest.raises(IndexError, match="ewr: gauge=11111, code=XX, pu=DD is not in the parameter sheet")),
],)
def test_is_multigauge(parameter_sheet, gauge, ewr, pu, expected_result):
	with expected_result as e:
		result = evaluate_EWRs.is_multigauge(parameter_sheet, gauge, ewr, pu)
		assert result == e

@pytest.mark.parametrize("gauge,ewr,pu,expected_result",[
	("414203", "VF" , "PU_0000260", nullcontext(True)),
	("414203", "WP2" , "PU_0000260", nullcontext(True)),
	("11111", "XX" , "DD", pytest.raises(IndexError, match="ewr: gauge=11111, code=XX, pu=DD is not in the parameter sheet")),
],)
def test_is_weirpool_gauge(parameter_sheet, gauge, ewr, pu, expected_result):
	with expected_result as e:
		result = evaluate_EWRs.is_weirpool_gauge(parameter_sheet, gauge, ewr, pu)
		assert result == e


@pytest.mark.parametrize("gauge,pu,ewr,expected_result",[
	("421090", "PU_0000130", "CF", "421088"),
],)
def test_get_second_multigauge(parameter_sheet, gauge, pu, ewr, expected_result):
	result = evaluate_EWRs.component_pull(parameter_sheet, gauge, pu, ewr, 'Multigauge')
	assert result == expected_result


@pytest.mark.parametrize("weirpool_type,level,EWR_info,expected_result",[
	("raising", 5 , {'LevelThresholdMin': 5, 'LevelThresholdMax': 10}, True),
	("raising", 4 , {'LevelThresholdMin': 5, 'LevelThresholdMax': 10}, False),
	("falling", 4 , {'LevelThresholdMin': 5, 'LevelThresholdMax': 10}, True),
	("falling", 11 , {'LevelThresholdMin': 5, 'LevelThresholdMax': 10}, False),
],)
def test_check_wp_level(weirpool_type, level, EWR_info,expected_result):
	result = evaluate_EWRs.check_wp_level(weirpool_type, level, EWR_info)
	assert result == expected_result


@pytest.mark.parametrize("level_change,EWR_info,expected_result",[
	(0.04, {'DrawdownRate': 0.04}, True),
	(0.05, {'DrawdownRate': 0.04}, False),
	(-1000, {'DrawdownRate': 0.04}, True),
	(0.03, {'DrawdownRate': 0.04}, True),
	(0.03, {'DrawdownRate': 0.0}, True),
	(-1, {'DrawdownRate': 0.0}, True),
	(1000000, {'DrawdownRate': 0.0}, True),
],)
def test_check_draw_down(level_change, EWR_info, expected_result):
	result = evaluate_EWRs.check_draw_down(level_change, EWR_info)
	assert result == expected_result


@pytest.mark.parametrize("EWR_info,iteration,flow,level,event,all_events,all_no_events,weirpool_type,level_change,total_event,expected_all_events,expected_event,dates",
[
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     0,	
	 50,
	 5,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 0.04,
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 1), 50)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     1,	
	 50,
	 5,
	[(dt.date(2012, 7, 1), 50)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 0.04,
	 1,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 1), 50),(dt.date(2012, 7, 2), 50)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     2,	
	 4,
	 5,
	[(dt.date(2012, 7, 1), 50),(dt.date(2012, 7, 2), 50)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 0.04,
	 2,
	{ 2012: [[(dt.date(2012, 7, 1), 50), (dt.date(2012, 7, 2), 50)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     2,	
	 4,
	 5,
	[(dt.date(2012, 7, 1), 50),(dt.date(2012, 7, 2), 50)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 0.04,
	 2,
	{ 2012: [[(dt.date(2012, 7, 1), 50), (dt.date(2012, 7, 2), 50)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
],)
def test_weirpool_check(EWR_info, iteration, flow, level, event, all_events, all_no_events, weirpool_type, level_change,total_event,
	expected_all_events, expected_event, dates):
	"""
	test 1:
	test 2:
	test 3:
	test 4: Same as test 3 but with period time
	"""
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	gap_track = 0
	
	event, all_events, gap_track, total_event = evaluate_EWRs.weirpool_check(EWR_info, iteration, flow, level, event, all_events, gap_track, 
               water_years, total_event, flow_date, weirpool_type, level_change)
	assert event == expected_event
	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info,flows,levels,weirpool_type,expected_all_events,expected_all_no_events,dates,masked_dates", [
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array([5]*2+[0]*363 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([8]*2+[0]*363 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'falling',
	 {2012: [[(dt.date(2012, 7, 1), 5), (dt.date(2012, 7, 2), 5)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1459]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array([5]*4+[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([8]*3+[11]*1 +[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'falling',
	 {2012: [[(dt.date(2012, 7, 1), 5), (dt.date(2012, 7, 2), 5), (dt.date(2012, 7, 3), 5)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1458]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	  ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array([5]*3+[4]*1+[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([8]*4 +[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'falling',
	 {2012: [[(dt.date(2012, 7, 1), 5), (dt.date(2012, 7, 2), 5), (dt.date(2012, 7, 3), 5)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1458]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array([5]*4+[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([8] + [7.98] + [7.90] + [7.80] +[0]*361 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'falling',
	 {2012: [[(dt.date(2012, 7, 1), 5), (dt.date(2012, 7, 2), 5)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1459]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	  ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array(  [0]*350 + [5]*15 + 
	 			[5]*15 + [0]*350 + 
				[0]*365 + 
				[0]*366),
	np.array(   [0]*350 + [8]*15 + 
	 			[8]*15 + [0]*350 + 
				[0]*365 + 
				[0]*366),
		'falling',
	 {2012: [[(dt.date(2013, 6, 16) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2013: [[(dt.date(2013, 7, 1) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2014: [], 
	  2015: []},
	 {2012: [[350]], 2013: [], 2014: [], 2015: [[1081]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array(  [0]*345 + [5]*15 + [0]*5 + 
	 			[0]*345 + [5]*15 + [0]*5 +
				[0]*345 + [5]*15 + [0]*5 + 
				[0]*345 + [5]*15 + [0]*6),
	np.array(  [0]*345 + [11]*15 + [0]*5 + 
	 			[0]*345 + [11]*15 + [0]*5 +
				[0]*345 + [11]*15 + [0]*5 + 
				[0]*345 + [11]*15 + [0]*6),
		'raising',
	 {2012: [[(dt.date(2013, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2013: [[(dt.date(2014, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2014: [[(dt.date(2015, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2015: [[(dt.date(2016, 6, 10) + dt.timedelta(days=i), 5) for i in range(15)]]},
	 {2012: [[345]], 2013: [[350]], 2014: [[350]], 2015: [[350],[6]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10},
	 np.array(  [0]*345 + [5]*15 + [0]*5 + 
	 			[0]*345 + [5]*15 + [0]*5 +
				[0]*345 + [5]*15 + [0]*5 + 
				[0]*345 + [5]*15 + [0]*6),
	np.array(  [0]*345 + [11]*15 + [0]*5 + 
	 			[0]*345 + [11]*15 + [0]*5 +
				[0]*345 + [11]*15 + [0]*5 + 
				[0]*345 + [11]*15 + [0]*6),
		'raising',
	 {2012: [[(dt.date(2013, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2013: [[(dt.date(2014, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2014: [[(dt.date(2015, 6, 11) + dt.timedelta(days=i), 5) for i in range(15)]], 
	  2015: [[(dt.date(2016, 6, 10) + dt.timedelta(days=i), 5) for i in range(15)]]},
	 {2012: [[345]], 2013: [[350]], 2014: [[350]], 2015: [[350],[6]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period(),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
],)
def test_weirpool_calc(EWR_info, flows, levels, weirpool_type, expected_all_events, expected_all_no_events, dates, masked_dates):
	"""
	1. test flow and level outside requirements at the same time
	2. test flow meeting and level not meeting requirements at the same time
	3. test flow not meeting and level meeting requirements at the same time 
	4. test drawdown not meeting requirements and event ending 
	5. test event across water year boundary
	6. test multiple events in a year in more than a year with raising type
	7. test multiple events in a year in more than a year with raising type with period time
	"""

	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	
	all_events  = evaluate_EWRs.weirpool_calc(EWR_info, flows, levels, water_years, weirpool_type, dates, masked_dates)


	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]




@pytest.mark.parametrize("EWR_info,iteration,level,level_change,event,all_events,all_no_events,total_event,expected_all_events,expected_event,dates",
[
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     0,	
	 50,
	 0.04,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0},
     0,	
	 6,
	 0.04,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 1), 6)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'MaxSpell': 11 ,'WithinEventGapTolerance':0},
     12,	
	 4,
	 0.04,
	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'MaxSpell': 13 ,'WithinEventGapTolerance':0},
     12,	
	 4,
	 0.04,
	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 14, 'Duration': 14, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     12,	
	 4,
	 0.04,
	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	  ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     11,	
	 6,
	 0.06,
	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(10)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(10)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	   ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 7, 'Duration': 7, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     371,	
	 4,
	 0.04,
	[(dt.date(2013, 6, 25) + dt.timedelta(days=i), 6) for i in range(12)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [[(dt.date(2013, 6, 25) + dt.timedelta(days=i), 6) for i in range(12)]], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	    ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 7, 'Duration': 7, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     371,	
	 4,
	 0.04,
	[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(13)],
	{2012:[[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)],
			[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(13)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 	    ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 7, 'Duration': 7, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     372,	
	 4,
	 0.04,
	[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)],
	{2012:[[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
		2013: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)]], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 	    ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 7, 'Duration': 7, 'MaxSpell': 300 ,'WithinEventGapTolerance':0},
     372,	
	 4,
	 0.04,
	[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)],
	{2012:[[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
		2013: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)]], 
		2014: [], 
		2015: []},
	[],	
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
])
def test_level_check(EWR_info, iteration, level, level_change, event, all_events, all_no_events, total_event,
	expected_all_events, expected_event, dates):
	'''
	1. Test level below threshold min
	2. Test level within min and max
	3. Test event length above max_duration
	4. Test event length within duration and max_duration
	5. Test event length below duration
	6. Test level drop above drawdown
	7. test last event part on last year below min duration and previous event year as well i.e. less than min duration
	8. test last event part on last year below min duration
	9. test last event part on last year equals or greater min duration
	10.test last event part on last year equals or greater min duration with period time
	'''
	# Tests with pandas datetime
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	level_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	gap_track = 0



	event, all_events, gap_track, total_event = evaluate_EWRs.level_check(EWR_info, iteration, level, level_change, 
																				event, all_events, 
																				gap_track ,water_years, total_event, level_date)

	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
				assert event == expected_all_events[year][i]

	#------------------------
	# Tests with period time
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# level_date = dates[iteration]
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# gap_track = 0



	# event, all_events, gap_track, total_event = evaluate_EWRs.level_check(EWR_info, iteration, level, level_change, 
	# 																			event, all_events, 
	# 																			gap_track ,water_years, total_event, level_date)

	# assert event == expected_event

	# for year in all_events:
	# 	for i, event in enumerate(all_events[year]):
	# 			assert event == expected_all_events[year][i]

# @pytest.mark.parametrize("EWR_info,iteration,level,level_change,event,all_events,all_no_events,total_event,expected_all_events,expected_event",
# [
# 	({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 10, 'duration': 10, 'gap_tolerance':0},
#      0,	
# 	 50,
# 	 0.04,
# 	[],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	 ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 10, 'duration': 10, 'gap_tolerance':0},
#      0,	
# 	 6,
# 	 0.04,
# 	[],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[(dt.date(2012, 7, 1), 6)],	
# 	 ),
# 	 ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 10, 'duration': 10, 'max_duration': 11 ,'gap_tolerance':0},
#      12,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	 ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 10, 'duration': 10, 'max_duration': 13 ,'gap_tolerance':0},
#      12,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)]], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	 ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 14, 'duration': 14, 'max_duration': 300 ,'gap_tolerance':0},
#      12,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(12)],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	  ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 10, 'duration': 10, 'max_duration': 300 ,'gap_tolerance':0},
#      11,	
# 	 6,
# 	 0.06,
# 	[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(10)],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(10)]], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	   ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 7, 'duration': 7, 'max_duration': 300 ,'gap_tolerance':0},
#      371,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2013, 6, 25) + dt.timedelta(days=i), 6) for i in range(12)],
# 	{2012:[], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [], 
# 		2013: [[(dt.date(2013, 6, 25) + dt.timedelta(days=i), 6) for i in range(12)]], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	    ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 7, 'duration': 7, 'max_duration': 300 ,'gap_tolerance':0},
#      371,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(13)],
# 	{2012:[[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)],
# 			[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(13)]], 
# 		2013: [], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# 	 	    ({'min_flow': 5, 'max_flow': 20, 'min_level': 5, 'max_level': 10, 'drawdown_rate': 0.04, 
# 	'min_event': 7, 'duration': 7, 'max_duration': 300 ,'gap_tolerance':0},
#      372,	
# 	 4,
# 	 0.04,
# 	[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)],
# 	{2012:[[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
# 	 2013:[], 
# 	 2014:[], 
# 	 2015:[]},
# 	{2012:[],
# 	 2014:[],
# 	 2013: [], 
# 	 2015:[]},
# 	 0,
# 	{ 2012: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(6)]], 
# 		2013: [[(dt.date(2013, 6, 24) + dt.timedelta(days=i), 6) for i in range(14)]], 
# 		2014: [], 
# 		2015: []},
# 	[],	
# 	 ),
# ])
# def test_level_check_period(EWR_info, iteration, level, level_change, event, all_events, all_no_events, total_event,
# 	expected_all_events, expected_event):
# 	'''
# 	1. Test level below threshold min
# 	2. Test level within min and max
# 	3. Test event length above max_duration
# 	4. Test event length within duration and max_duration
# 	5. Test event length below duration
# 	6. Test level drop above drawdown
# 	7. test last event part on last year below min duration and previous event year as well i.e. less than min duration
# 	8. test last event part on last year below min duration
# 	9. test last event part on last year equals or greater min duration
# 	'''
# 	# Tests with pandas datetime
# 	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
# 	level_date = dates[iteration]
# 	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
# 	gap_track = 0



# 	event, all_events, gap_track, total_event = evaluate_EWRs.level_check(EWR_info, iteration, level, level_change, 
# 																				event, all_events, 
# 																				gap_track ,water_years, total_event, level_date)

# 	assert event == expected_event

# 	for year in all_events:
# 		for i, event in enumerate(all_events[year]):
# 				assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,levels,expected_all_events,expected_all_no_events,dates,masked_dates",[
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 14, 'Duration': 14, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [0]*350 + [6]*15 + 
	 			[6]*15 + [0]*350 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2013, 6, 16) + dt.timedelta(days=i), 6) for i in range(15)]], 
	  2013: [[(dt.date(2013, 6, 16) + dt.timedelta(days=i), 6) for i in range(30)]], 
	  2014: [], 
	  2015: []},
	 {2012: [[350]], 2013: [], 2014: [], 2015: [[1081]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 14, 'Duration': 14, 'MaxSpell': 400 ,'WithinEventGapTolerance':0},
	np.array(   [0]*350 + [6]*15 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2013, 6, 16) + dt.timedelta(days=i), 6) for i in range(15)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[350]], 2013: [], 2014: [], 2015: [[1096]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 14, 'Duration': 14, 'MaxSpell': 800 ,'WithinEventGapTolerance':0},
	np.array(   [6]*365 + 
	 			[6]*365 + 
				[6]*365 + 
				[6]*100 + [0]*266),
	 {2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(365)]], 
	  2013: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(365+365)]], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[731]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 14, 'Duration': 14, 'MaxSpell': 800 ,'WithinEventGapTolerance':0},
	np.array( [6]*100+[0]*1+[6]*264  
			+ [6]*100+[0]*1+[6]*264 	
			+ [6]*100+[0]*1+[6]*264 
			+ [6]*100+[0]*1+[6]*265),
	 {  2012: [[(dt.date(2012, 7, 1)+dt.timedelta(days=i), 6) for i in range(100)],
		       [(dt.date(2012, 10, 10)+dt.timedelta(days=i), 6) for i in range(264)]], 
		2013: [[(dt.date(2012, 10, 10)+dt.timedelta(days=i), 6) for i in range(264+100)],
			   [(dt.date(2013, 10, 10)+dt.timedelta(days=i), 6) for i in range(264)]	
				], 
		2014: [[(dt.date(2013, 10, 10)+dt.timedelta(days=i), 6) for i in range(264+100)],
			   [(dt.date(2014, 10, 10)+dt.timedelta(days=i), 6) for i in range(264)]], 
		2015: [[(dt.date(2014, 10, 10)+dt.timedelta(days=i), 6) for i in range(264+100)],
			   [(dt.date(2015, 10, 10)+dt.timedelta(days=i), 6) for i in range(265)]]},
	 {2012: [[1]], 2013: [[1]], 2014: [[1]], 2015: [[1]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 5, 'Duration': 5, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [6]*8 + [5.98]*1 + [5.1]*1+ [0]*355 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012, 7, 1) + dt.timedelta(days=i), 6) for i in range(8)] + [(dt.date(2012, 7, 9) , 5.98)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1452]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 5, 'Duration': 5, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [0]*361 + [6]*4 +
	 			[6]*4 + [0]*361 + 
				[0]*365 + 
				[0]*366),
	 {2012: [], 
	  2013: [[(dt.date(2013, 6, 27) + dt.timedelta(days=i), 6) for i in range(8)]], 
	  2014: [], 
	  2015: []},
	 {2012: [[361]], 2013: [], 2014: [], 2015: [[1092]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 5, 'Duration': 5, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [0]*360 + [6]*5 +
	 			[6]*4 + [0]*361 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(5)],
		   [(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(9)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[360]], 2013: [], 2014: [], 2015: [[1092]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 5, 'Duration': 5, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [0]*360 + [6]*5 +
	 			[6]*5 + [0]*360 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(5)]], 
	  2013: [[(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(10)]], 
	  2014: [], 
	  2015: []},
	 {2012: [[360]], 2013: [], 2014: [], 2015: [[1091]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	(
		{'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 5, 'Duration': 5, 'MaxSpell': 100 ,'WithinEventGapTolerance':0},
	np.array(   [0]*360 + [6]*5 +
	 			[6]*5 + [0]*360 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(5)]], 
	  2013: [[(dt.date(2013, 6, 26) + dt.timedelta(days=i), 6) for i in range(10)]], 
	  2014: [], 
	  2015: []},
	 {2012: [[360]], 2013: [], 2014: [], 2015: [[1091]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period(),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	),
],)
def test_lake_calc(EWR_info, levels, expected_all_events, expected_all_no_events, dates, masked_dates):
	"""
	0: when event start and finish goes beyond boundary of 2 water years 
	   then : first year records the event up to the last of day of the water year
	   		  second year records the whole event
	1: when event start and finish the same water year on the last day of the water year 30-Jun 
	   then : first year records the event up to the last of day of the water year
	2: when event start and finish goes beyond boundary of 4 water years and finished within the 4th year. Event last for the whole
		duration od 1st, 2nd and 3rd year and partially on the 4th year. total days 1195 (365+365+365+100)
	   then : first year records the event up to the last of day of the water year (365 days)
	   		  second year records the event up to the last of day of the water year (365+365 days)
			  third year record nothing because total event up to end of year is greater than maximum duration (365+365+365 > 800)
			  forth year record nothing because total event up to end event is greater than maximum duration (365+365+365+100 > 800)
	3: having multiple events starting and finishing throughout all 4 water years and each year the first event drops below threshold for 1 day after 100 days.
		example flows:
			                    year 1: 100 days above threshold + 1 day below + 264 days above threshold
			                    year 2: 100 days above threshold + 1 day below + 264 days above threshold
			                    year 3: 100 days above threshold + 1 day below + 264 days above threshold
			                    year 4: 100 days above threshold + 1 day below + 265 days above threshold
	   then : first year records 1 event of 100 days and 1 event of 264 days
	   		  second year records 1 event of 264+100 days and 1 event of 264 days	
	   		  second year records 1 event of 264+100 days and 1 event of 264 days	
	   		  second year records 1 event of 264+100 days and 1 event of 264 days	
	4: test drawdown drop above the drawdown rate
	5: test last event part on last year below min duration and previous event year as well i.e. less than min duration
	6: test last event part on last year below min duration
	7: test last event part on last year equals or greater min duration
	8: same as 7 but with period time
	"""
	
	# Tests with pandas datetime
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	
	all_events   = evaluate_EWRs.lake_calc(EWR_info, levels, water_years, dates, masked_dates)


	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]
	#---------------------------
	# Tests with period time
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	
	# all_events   = evaluate_EWRs.lake_calc(EWR_info, levels, water_years, dates, masked_dates)


	# for year in all_events:
	# 	assert len(all_events[year]) == len(expected_all_events[year])
	# 	for i, event in enumerate(all_events[year]):
	# 		assert event == expected_all_events[year][i]


@pytest.mark.parametrize('gauge,pu,ewr,component,expected_result',[
	('409025','PU_0000253','NestS1','TriggerDay', 15),
	('409025','PU_0000253','NestS1','TriggerMonth', 9),
	('414203','PU_0000260','NestS1a','DrawDownRateWeek', 0.03),
],)
def test_component_pull_nest(gauge, pu, ewr, component, expected_result):
	'''
	1. Test pulling TriggerDay
	2. Test pulling TriggerMonth
	'''
	EWR_table = data_inputs.get_EWR_table('./unit_testing_files/MURRAY_MDBA_update_nest.csv')

	assert  evaluate_EWRs.component_pull(EWR_table, gauge, pu, ewr, component) == expected_result

@pytest.mark.parametrize("EWR_info,iteration,flow,flow_percent_change,event,all_events,all_no_events,total_event,expected_all_events,expected_event,dates",
[
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     0,	
	 4,
	 0,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     0,	
	 6,
	 0,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 1), 6)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30 ,'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     100,	
	 4,
	 0,
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(30)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(30)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     96,	
	 4,
	 0,
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	 	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     98,	
	 6,
	 -40,
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	 	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     97,	
	 21,
	 -40,
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)]+ [(dt.date(2012, 10, 6) , 21)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': "10%", 
           'MinSpell': 30, 'Duration': 30, 'WithinEventGapTolerance':0, 'TriggerMonth': 9,
           'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12},
     97,	
	 21,
	 -40,
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 9, 9) + dt.timedelta(days=i), 6) for i in range(26)] + [(dt.date(2012, 10, 5) , 10)]+ [(dt.date(2012, 10, 6) , 21)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),

])
def test_nest_flow_check(EWR_info, iteration, flow, flow_percent_change, event, all_events,
							all_no_events, total_event, expected_all_events, expected_event, dates):
	'''
	0. Test flow below threshold min
	1. Test flow above threshold min
	2. Test event length greater or equal min_event
	3. Test event length less than min_event
	4. Test level percent drop above max drawdown while flow is within range
	5. Test level percent drop above max drawdown while flow is above max flow
	6. Same as 5 but with with period date instead of pandas datetime
	'''
	# Tests with pandas datetime
	# non changing variable
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	gap_track = 0
	iteration_no_event = 0

	event, all_events, gap_track, total_event, iteration_no_event = evaluate_EWRs.nest_flow_check(EWR_info, iteration, flow, 
																		event, all_events, gap_track, 
                        													water_years, total_event, flow_date, flow_percent_change, iteration_no_event)
	
	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
				assert event == expected_all_events[year][i]
	#--------------------------
	# Tests with period time
	# non changing variable
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# flow_date = dates[iteration]
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# gap_track = 0
	# iteration_no_event = 0

	# event, all_events, gap_track, total_event, iteration_no_event = evaluate_EWRs.nest_flow_check(EWR_info, iteration, flow, 
	# 																	event, all_events, gap_track, 
    #                     													water_years, total_event, flow_date, flow_percent_change, iteration_no_event)
	
	# assert event == expected_event

	# for year in all_events:
	# 	for i, event in enumerate(all_events[year]):
	# 			assert event == expected_all_events[year][i]

@pytest.mark.parametrize("EWR_info,flows,expected_all_events,expected_all_no_events,dates",[
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*30 +[0]*259 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012, 9, 15) + dt.timedelta(days=i), 10) for i in range(30)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1355]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*29 +[0]*260 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(29)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*91 + [10]*31 +[0]*243 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*120 +[0]*169 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(108)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	  {2012: [[76]], 2013: [], 2014: [], 2015: [[1277]]},
	  pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*30 + [8] +[0]*258 + # 20% Drawdown
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(30)] ],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1355]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),

	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*30 + [9.5] +[0]*258 + # 5% Drawdown
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(30)] + [(dt.date(2012,10,15) , 9.5)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1354]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 11, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*30 + [15] + [12] + [0]*257 + # 26% Drawdown above max flow
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(30)] + [(dt.date(2012,10,15) , 15)]+[(dt.date(2012,10,16) , 12)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1353]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*365 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*5 +[0] + [10]*5 +[0]*278 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(5)],[(dt.date(2012,9,21) + dt.timedelta(days=i), 10) for i in range(5)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30, 
	   'WithinEventGapTolerance':0, 'TriggerMonth': 9,'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	np.array(   [0]*76 + [10]*5 +[0] +[10]*35 +[0]*248 +
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	 {2012: [[(dt.date(2012,9,15) + dt.timedelta(days=i), 10) for i in range(5)], [(dt.date(2012,9,21) + dt.timedelta(days=i), 10) for i in range(35)]],
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[82]], 2013: [], 2014: [], 2015: [[1344]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30,
	  'WithinEventGapTolerance': 0, 'TriggerMonth': 9, 'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	 np.array([0] * 71 + [10]*35 + [0]*259 +   # event begins before trigger day
			  [0] * 365 +
			  [0] * 365 +
			  [0] * 366),
	 {2012: [[(dt.date(2012, 9, 15) + dt.timedelta(days=i), 10) for i in range(30)]],
	  2013: [],
	  2014: [],
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1355]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'DrawdownRate': "10%", 'MinSpell': 30, 'Duration': 30,
	  'WithinEventGapTolerance': 0, 'TriggerMonth': 9, 'TriggerDay': 15, 'StartMonth': 9, 'EndMonth': 12, 'EndDay': None},
	 np.array([0] * 71 + [10]*35 + [0]*259 +   # event begins before trigger day
			  [0] * 365 +
			  [0] * 365 +
			  [0] * 366),
	 {2012: [[(dt.date(2012, 9, 15) + dt.timedelta(days=i), 10) for i in range(30)]],
	  2013: [],
	  2014: [],
	  2015: []},
	 {2012: [[76]], 2013: [], 2014: [], 2015: [[1355]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
	
],)  
def test_nest_calc_percent_trigger(EWR_info, flows, expected_all_events, expected_all_no_events, dates):
	"""
	0: Event triggered and above min_event 
	1: Event triggered and below min_event
	2: Event miss the trigger - Failing
	3: Event triggered and extend to the cut date
	4: Event triggered drawdown is above drawdown rate and flow within the range
	5: Event triggered drawdown is below drawdown rate and flow within the range
	6: Event triggered drawdown is above drawdown rate and flow is above the range
	7: Flow never reaches min flow threshold - Failing
	8: Event Start-Finish and Start-Finish within the trigger window - Failing
	9: Event Start-Finish and Fail length and another Start within the trigger window and Succeed 
	10: Same as 9 but with period date instead of pandas datetime
	
	"""
	# Tests for pandas datetime
	# non changing parameters
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	
	all_events   = evaluate_EWRs.nest_calc_percent_trigger(EWR_info, flows, water_years, dates)
								
	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]
	#-------------------------
	# Tests for period time
	# non changing parameters
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	
	# all_events   = evaluate_EWRs.nest_calc_percent_trigger(EWR_info, flows, water_years, dates)
								
	# for year in all_events:
	# 	assert len(all_events[year]) == len(expected_all_events[year])
	# 	for i, event in enumerate(all_events[year]):
	# 		assert event == expected_all_events[year][i]

@pytest.mark.parametrize("EWR_info,iteration,flow,level,event,all_events,all_no_events,weirpool_type,levels,total_event,expected_all_events,expected_event,dates",
[
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0,'DrawDownRateWeek' : "0.3"},
     2,	
	 10,
	 5,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 np.array(  [5] + [5] + [5] + [0]*365 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 3), 10)],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0,'DrawDownRateWeek' : "0.3"},
     2,	
	 3,
	 5,
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 np.array(  [5] + [5] + [5] + [0]*365 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))	
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0,'DrawDownRateWeek' : "0.3"},
     6,	
	 10,
	 5,
	[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(6)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 np.array(  [5] + [5] + [5] + [5] + [5] + [5] + [4.5] + [0]*358 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 0,
	{ 2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(6)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'DrawdownRate': 0.04, 
	'MinSpell': 10, 'Duration': 10, 'WithinEventGapTolerance':0,'DrawDownRateWeek' : "0.3"},
     6,	
	 10,
	 5,
	[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(6)],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 "raising",
	 np.array(  [5] + [5] + [5] + [5] + [5] + [5] + [4.5] + [0]*358 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	 0,
	{ 2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(6)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
],)
def test_nest_weirpool_check(EWR_info, iteration, flow, level, event, all_events, all_no_events, weirpool_type, levels,total_event,
	expected_all_events, expected_event, dates):
	"""
	0: level, flow, and drawdown meets requirement
	1: level and drawdown meets requirement and flow does not
	2: level and flow meets requirement and drawdown  does not
	3: same as 2 but with period time instead of pandas datetime
	"""
	# Tests with pandas datetime
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	gap_track = 0
	
	event, all_events, gap_track, total_event = evaluate_EWRs.nest_weirpool_check(EWR_info, iteration, flow, level, 
									event, all_events, gap_track, 
               						water_years, total_event, flow_date, weirpool_type, levels)
	assert event == expected_event
	assert all_events == expected_all_events
	#----------------------------
	# Tests with period time
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# flow_date = dates[iteration]
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# gap_track = 0
	
	# event, all_events, gap_track, total_event = evaluate_EWRs.nest_weirpool_check(EWR_info, iteration, flow, level, 
	# 								event, all_events, gap_track, 
    #            						water_years, total_event, flow_date, weirpool_type, levels)
	# assert event == expected_event
	# assert all_events == expected_all_events

#TODO: delete the references to the minimum level requirements - they are no longer used.
@pytest.mark.parametrize("EWR_info,flows,levels,weirpool_type,expected_all_events,expected_all_no_events,dates,masked_dates", [
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array([5]*2+[0]*363 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([8]*2+[0]*363 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'raising',
	 {2012: [], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array([0]*62+ [5]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([0]*62+ [8]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'raising',
	 {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(30)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[62]], 2013: [], 2014: [], 2015: [[1369]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array([0]*62+ [4]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([0]*62+ [8]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'raising',
	 {2012: [], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [], 2013: [], 2014: [], 2015: [[1461]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array([0]*62+ [5]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([0]*62+ [3]*30+ [0]*273 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'raising',
	 {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(30)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[62]], 2013: [], 2014: [], 2015: [[1369]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array([0]*62+ [5]*30+ [5]*7+ [0]*266 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
	np.array([0]*62+ [8]*30+ [8]*5+ [7.9] + [7.6] + [0]*266 + 
	 			[0]*365 + 
				[0]*365 + 
				[0]*366),
		'raising',
	 {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(36)]], 
	  2013: [], 
	  2014: [], 
	  2015: []},
	 {2012: [[62]], 2013: [], 2014: [], 2015: [[1363]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	  ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array(  [5]*365 + 
	 			[5]*365 + 
				[5]*365 + 
				[5]*366),
	np.array(   [8]*365 +
	 			[8]*365 + 
				[8]*365 + 
				[8]*366),
		'raising',
	 {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2013: [[(dt.date(2013,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2014: [[(dt.date(2014,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2015: [[(dt.date(2015,9,1) + dt.timedelta(days=i), 5) for i in range(122)]]},
	 {2012: [[62]], 2013: [[243]], 2014: [[243]], 2015: [[243], [182]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	  ({'FlowThresholdMin': 5, 'FlowThresholdMax': 20, 'LevelThresholdMin': 5, 'LevelThresholdMax': 10, 'WithinEventGapTolerance':0,
	 'DrawdownRate': 0.04, 'MinSpell': 10, 'Duration': 10, 'DrawDownRateWeek' : "0.3",
	 'StartMonth': 9, 'EndMonth': 12, 'StartDay': None, 'EndDay': None},
	 np.array(  [5]*365 + 
	 			[5]*365 + 
				[5]*365 + 
				[5]*366),
	np.array(   [8]*365 +
	 			[8]*365 + 
				[8]*365 + 
				[8]*366),
		'raising',
	 {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2013: [[(dt.date(2013,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2014: [[(dt.date(2014,9,1) + dt.timedelta(days=i), 5) for i in range(122)]], 
	  2015: [[(dt.date(2015,9,1) + dt.timedelta(days=i), 5) for i in range(122)]]},
	 {2012: [[62]], 2013: [[243]], 2014: [[243]], 2015: [[243], [182]]},
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period(),
	 pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
],)
def test_nest_calc_weirpool(EWR_info, flows, levels, weirpool_type, expected_all_events, expected_all_no_events, dates, masked_dates):
	"""
	0: test event meeting requirements outside time window
	1: test event meeting requirements inside time window
	2: test event meeting requirements inside time window flow not meeting requirements
	3: test event meeting requirements inside time window level not meeting requirements - this should still pass as level no longer considered
	4: test event meeting requirements inside time window drawdown not meeting requirements
	5. test meeting requirements all the time over water years. save any events at year boundary.
	6. same as 5 but with period time instead of pandas datetime
	"""
	# Tests for pandas datetime
	# non changing parameters
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	df_F = pd.DataFrame(index=dates)
	masked_dates = evaluate_EWRs.mask_dates(EWR_info, df_F)
	
	all_events   = evaluate_EWRs.nest_calc_weirpool(EWR_info, flows, levels, water_years, dates, masked_dates, weirpool_type )

	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]
	#---------------------------
	# Tests for period time
	# non changing parameters
	# water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	# df_F = pd.DataFrame(index=dates)
	# masked_dates = evaluate_EWRs.mask_dates(EWR_info, df_F)
	
	# all_events   = evaluate_EWRs.nest_calc_weirpool(EWR_info, flows, levels, water_years, dates, masked_dates, weirpool_type )

	# for year in all_events:
	# 	assert len(all_events[year]) == len(expected_all_events[year])
	# 	for i, event in enumerate(all_events[year]):
	# 		assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,events,expected_result",[
	({'MinSpell': 10},
	{2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(10)]], 
	  2013: [[(dt.date(2013,9,1) + dt.timedelta(days=i), 5) for i in range(5)]], 
	  2014: [[(dt.date(2014,9,1) + dt.timedelta(days=i), 5) for i in range(10)],[(dt.date(2014,10,1) + dt.timedelta(days=i), 5) for i in range(5)]], 
	  2015: [[(dt.date(2015,9,1) + dt.timedelta(days=i), 5) for i in range(15)]]},

	  {2012: [[(dt.date(2012,9,1) + dt.timedelta(days=i), 5) for i in range(10)]], 
	  2013: [], 
	  2014: [[(dt.date(2014,9,1) + dt.timedelta(days=i), 5) for i in range(10)]], 
	  2015: [[(dt.date(2015,9,1) + dt.timedelta(days=i), 5) for i in range(15)]]}
	  ),
],)
def test_filter_min_events(EWR_info,events,expected_result):
	result = evaluate_EWRs.filter_min_events(EWR_info, events)
	assert result == expected_result

@pytest.mark.parametrize("multigauge,expected_result",[(
	True, "multigauge"
	),
	(False, "single"
	),
	(True, "multigauge"
	),
])
def test_get_gauge_calc_type(multigauge,expected_result):
	calc_type = evaluate_EWRs.get_gauge_calc_type(multigauge)
	assert calc_type == expected_result

@pytest.mark.parametrize("function_name, expected_result",[
	('ctf_handle','ctf_handle'),
	('ctf_handle_multi','ctf_handle_multi'),
])
def test_get_handle_function(function_name, expected_result):
	result = evaluate_EWRs.get_handle_function(function_name)
	assert result.__name__ == expected_result

@pytest.mark.parametrize("args,function_name,expected_result",[
	({"pu": "pu" , 
	'gauge': 'gauge', 
	"ewr": "ewr", 
	"EWR_table": "EWR_table", 
	"df_F": "df_F", 
	"df_L": "df_L",
	"PU_df": "PU_df", 
	},
		'ctf_handle', 
	{"pu": "pu" , 
	'gauge': 'gauge', 
	"ewr": "ewr", 
	"EWR_table": "EWR_table", 
	"df_F": "df_F", 
	"PU_df": "PU_df", 
	}),
	({"pu": "pu" , 
	'gauge': 'gauge', 
	"ewr": "ewr", 
	"EWR_table": "EWR_table", 
	"df_F": "df_F", 
	"df_L": "df_L",
	"PU_df": "PU_df", 
	},
		'level_handle', 
	{"pu": "pu" , 
	'gauge': 'gauge', 
	"ewr": "ewr", 
	"EWR_table": "EWR_table", 
	"df_L": "df_L", 
	"PU_df": "PU_df", 
	}),
])
def test_build_args(args, function_name, expected_result):
	function = evaluate_EWRs.HANDLING_FUNCTIONS[function_name]
	result = evaluate_EWRs.build_args(args, function)
	assert result == expected_result

@pytest.mark.parametrize("month,year,expected_result",[
	(1,2000,2000),
	(7,2000,1999),
	(6,2000,2000),
])
def test_get_water_year(month,year,expected_result):
	result = evaluate_EWRs.get_water_year(month, year)
	assert result == expected_result

@pytest.mark.parametrize("month,year,expected_result",[
	(1,2000,31),
	(2,2023,28),
	(2,2024,29),
])
def test_get_days_in_month(month, year, expected_result):
	result = evaluate_EWRs.get_days_in_month(month, year)
	assert result == expected_result


@pytest.mark.parametrize("iteration_date,data_length",[
	(dt.date(2013,6,30), 365),
	(dt.date(2016,6,30), 366),
])
def test_filter_last_year_flows(iteration_date,data_length):
	#TODO: add period time test
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_data = np.array([0]*365 + [0]*365 + [0]*365 + [0]*366)
	flows_series = pd.Series(flows_data, index=dates)
	flows = evaluate_EWRs.filter_last_year_flows(flows_series, iteration_date)
	assert len(flows) == data_length
	
@pytest.mark.parametrize("iteration_date,data_length",[
	(dt.date(2013,6,30), 365),
	(dt.date(2014,6,30), 2*365),
	(dt.date(2015,6,30), 3*365),
	(dt.date(2016,6,30), 2*365+366),
])
def test_filter_last_three_years_flows(iteration_date, data_length):
	#TODO: add period time test
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_data = np.array([0]*365 + [0]*365 + [0]*365 + [0]*366)
	flows_series = pd.Series(flows_data, index=dates)
	flows = evaluate_EWRs.filter_last_three_years_flows(flows_series, iteration_date)
	assert len(flows) == data_length


@pytest.mark.parametrize("flows,start,end,flow_date,expected_start,expected_end",[
	(np.array([0]*365 + 
			  [0]*365 + 
			  [0]*365 + 
			  [0]*366),
			  9,
			  9, 
			  dt.date(2013,6,30),
			  f'{2012}-09-01',
			  f'{2012}-09-30'
			  ),
	(np.array([0]*365 + 
			  [0]*365 + 
			  [0]*365 + 
			  [0]*366),
			  9,
			  12, 
			  dt.date(2013,6,30),
			  f'{2012}-09-01',
			  f'{2012}-12-31'
			  ),
	(np.array([0]*365 + 
			  [0]*365 + 
			  [0]*365 + 
			  [0]*366),
			  9,
			  1, 
			  dt.date(2013,6,30),
			  f'{2012}-09-01',
			  f'{2013}-01-31'
			  ),
])
def test_filter_timing_window_std(flows, start, end, flow_date, expected_start, expected_end):
	#TODO add period time test
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows, index=dates)
	result = evaluate_EWRs.filter_timing_window_std(flows_series, flow_date, start, end)
	assert result.index[0].strftime('%Y-%m-%d') == expected_start
	assert result.index[-1].strftime('%Y-%m-%d') == expected_end


@pytest.mark.parametrize("flows,start,end,flow_date,expected_start,expected_end",[
	(np.array([0]*365 + 
			  [0]*365 + 
			  [0]*365 + 
			  [0]*366),
			  1,
			  8, 
			  dt.date(2013,6,30),
			   f'{2013}-01-01',
			  f'{2012}-08-31'
			  ),
	(np.array([0]*365 + 
			  [0]*365 + 
			  [0]*365 + 
			  [0]*366),
			  2,
			  8, 
			  dt.date(2013,6,30),
			   f'{2013}-02-01',
			  f'{2012}-08-31'
			  ),
])
def test_filter_timing_window_non_std(flows, start, end, flow_date, expected_start, expected_end):
	#TODO: add period time test
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows, index=dates)
	result = evaluate_EWRs.filter_timing_window_non_std(flows_series, flow_date, start, end)
	assert result.index[0].strftime('%Y-%m-%d') == expected_start
	assert result.index[-1].strftime('%Y-%m-%d') == expected_end


@pytest.mark.parametrize("EWR_info,flows,event,all_events,all_no_events,expected_all_events,expected_event,flow_date,dates",
[
	({"LowReleaseWindowStart":1, 
	  "LowReleaseWindowEnd":8,
	  "HighReleaseWindowStart":9, 
	  "HighReleaseWindowEnd":12,
	  'Code': "CLLMM1a",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),	
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [[(dt.date(2013,6,30) , 3228000)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2013,6,30) , 3228000)],
	dt.date(2013,6,30),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	 ({"LowReleaseWindowStart":1, 
	  "LowReleaseWindowEnd":8,
	  "HighReleaseWindowStart":9, 
	  "HighReleaseWindowEnd":12,
	  'Code': "CLLMM1a",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000
	  },
     np.array([5000]*62 + [5000]*122 + [5000]*181 + 
			  [5000]*62 + [5000]*122 + [5000]*181 +
			  [5000]*62 + [5000]*122 + [5000]*181 +
			  [5000]*62 + [5000]*122 + [5000]*182 ),	
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	dt.date(2013,6,30),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({"LowReleaseWindowStart":1, 
	  "LowReleaseWindowEnd":8,
	  "HighReleaseWindowStart":9, 
	  "HighReleaseWindowEnd":12,
	  'Code': "CLLMM1b",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),	
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [[(dt.date(2015,6,30) , 9684000)]], 
		2015: []},
	[(dt.date(2015,6,30) , 9684000)],
	dt.date(2015,6,30),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	 ),
	({"LowReleaseWindowStart":1, 
	  "LowReleaseWindowEnd":8,
	  "HighReleaseWindowStart":9, 
	  "HighReleaseWindowEnd":12,
	  'Code': "CLLMM1b",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),	
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [[(dt.date(2015,6,30) , 9684000)]], 
		2015: []},
	[(dt.date(2015,6,30) , 9684000)],
	dt.date(2015,6,30),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
	 ),
])
def test_barrage_flow_check(EWR_info,flows,event,all_events,all_no_events,expected_all_events,expected_event,flow_date,dates):
	"""
	1:
	2: 
	3:
	4: Same as 3 but with period time instead of pandas datetime
	"""
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows, index=dates)

	event, all_events = evaluate_EWRs.barrage_flow_check(EWR_info, flows_series, event, all_events, flow_date)
	
	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
				assert event == expected_all_events[year][i]



@pytest.mark.parametrize("EWR_info,flows,expected_all_events,dates",[
	({'LowReleaseWindowStart':1, 
	  'LowReleaseWindowEnd':8,
	  'HighReleaseWindowStart':9, 
	  'HighReleaseWindowEnd':12,
	  'Code': "CLLMM1_a",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000,
	  'Duration': 1
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),
			  { 2012:[[(dt.date(2013,6,30) , 3228000)]], 
				2013:[[(dt.date(2014,6,30) , 3228000)]], 
				2014:[[(dt.date(2015,6,30) , 3228000)]], 
				2015:[[(dt.date(2016,6,30) , 3233000)]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
	({'LowReleaseWindowStart':1, 
	  'LowReleaseWindowEnd':8,
	  'HighReleaseWindowStart':9, 
	  'HighReleaseWindowEnd':12,
	  'Code': "CLLMM1_b",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000,
	  'Duration': 1
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),
			  { 2012:[], 
				2013:[], 
				2014:[[(dt.date(2015,6,30) , 9684000)]], 
				2015:[[(dt.date(2016,6,30) , 9689000)]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
				),
({'LowReleaseWindowStart':1, 
	  'LowReleaseWindowEnd':8,
	  'HighReleaseWindowStart':9, 
	  'HighReleaseWindowEnd':12,
	  'Code': "CLLMM1_b",
	  'AnnualBarrageFlow': 2000000,
	  'ThreeYearsBarrageFlow': 6000000,
	  'Duration': 1
	  },
     np.array([5000]*62 + [16500]*122 + [5000]*181 + 
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*181 +
			  [5000]*62 + [16500]*122 + [5000]*182 ),
			  { 2012:[], 
				2013:[], 
				2014:[[(dt.date(2015,6,30) , 9684000)]], 
				2015:[[(dt.date(2016,6,30) , 9689000)]]},
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
				),
])
def test_barrage_flow_calc(EWR_info,flows,expected_all_events,dates):
	"""
	1.
	2.
	3. Same as 2 but with period time instead of pandas datetime
	"""
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows, index=dates)
	all_events = evaluate_EWRs.barrage_flow_calc(EWR_info, flows_series, water_years, dates)

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("values,expected_result",[
	(
	[1,2,3,4,5,6],
	[1, 1, 1, 1, 1]
	),
	(
	[6,5,4,3,2,1],
	[-1, -1, -1, -1, -1]
	),
])
def test_calculate_change(values, expected_result):
	result = evaluate_EWRs.calculate_change(values)
	assert result == expected_result

@pytest.mark.parametrize("values,expected_result",[
	(
	[1,2,3,4,5,6],
	[2.0, 3.0, 4.0, 5.0]
	),
	(
	[-1,-2,-3,-4,-5,-6],
	[-2.0, -3.0, -4.0, -5.0]
	),
])
def test_rolling_average(values, expected_result):
	result = evaluate_EWRs.rolling_average(values, 3)
	assert result == expected_result

@pytest.mark.parametrize("flows,EWR_info,interation,mode,period,expected_result",[
	( [3000]*80 + [3000+460] + [3000+460+460] + [3000+460+460+460] + [3000+460+460+460]*80,
	  {'MaxLevelChange': 450,
       'DrawdownRate': 200},
	  90,
	  "backwards",
	  3,
	  False
	),
	( [3000]*80 + [3000+450] + [3000+450+450] + [3000+450+450+450] + [3000+450+450+450]*80,
	  {'MaxLevelChange': 450,
       'DrawdownRate': 200},
	  90,
	  "backwards",
	  3,
	  True
	),
	( [3000]*95 + [3000-200] + [3000-200-200] + [3000-200-200-200] + [3000-200-200-200-200]*80,
	  {'MaxLevelChange': 450,
       'DrawdownRate': 200},
	  90,
	  "forwards",
	  3,
	  True
	),
	( [3000]*90 + [3000-210] + [3000-210-210] + [3000-210-210-210] + [3000-210-210-210-210]*80,
	  {'MaxLevelChange': 450,
       'DrawdownRate': 200},
	  90,
	  "forwards",
	  3,
	  False
	),
	( [3000]*90 + [3000+210] + [3000+210+210] + [3000+210+210+210] + [3000+210+210+210+210]*80,
	  {'MaxLevelChange': 450,
       'DrawdownRate': 200},
	  90,
	  "forwards",
	  3,
	  True
	),
])
def test_check_period_flow_change(flows, EWR_info, interation, mode, period, expected_result):
	result = evaluate_EWRs.check_period_flow_change(flows, EWR_info, interation, mode, period)
	assert result == expected_result


@pytest.mark.parametrize("dates", [
	(pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
])
def test_get_last_year_peak(dates):
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_data = np.array([0]*300 + [400] + [0]*64  + [0]*365 + [0]*365 + [0]*366)
	flows_series = pd.Series(flows_data, index=dates)
	result = evaluate_EWRs.get_last_year_peak(flows_series, dt.date(2013,6,30))
	assert result == 400

@pytest.mark.parametrize("dates", [
	(pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))),
	pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d')).to_period()
])
def test_get_last_year_low(dates):
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_data = np.array([400]*300 + [100] + [400]*64  + [0]*365 + [0]*365 + [0]*366)
	flows_series = pd.Series(flows_data, index=dates)
	result = evaluate_EWRs.get_last_year_low(flows_series, dt.date(2013,6,30))
	assert result == 100


@pytest.mark.parametrize("EWR_info,levels,last_year_peak,expected_result,dates",[
	( {'PeakLevelWindowStart':9,
	     		'PeakLevelWindowEnd':12},
		np.array([100]*70 + [500] + [100]*294),
		500.,
		True,
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2013-06-30', '%Y-%m-%d'))
	),
	(  {'PeakLevelWindowStart':9,
	     		'PeakLevelWindowEnd':12},
		np.array([100]*40 + [500] + [100]*324),
		500.,
		False,
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2013-06-30', '%Y-%m-%d'))
	),
	(  {'PeakLevelWindowStart':9,
	     		'PeakLevelWindowEnd':12},
		np.array([100]*40 + [500] + [100]*324),
		500.,
		False,
		pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2013-06-30', '%Y-%m-%d')).to_period()
	),
])
def test_last_year_peak_within_window(EWR_info, levels, last_year_peak, expected_result, dates):
	# dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2013-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(levels, index=dates)
	result = evaluate_EWRs.last_year_peak_within_window(last_year_peak, flows_series,  EWR_info)
	assert result == expected_result

@pytest.mark.parametrize("EWR_info,levels,last_year_peak,expected_result",[
	( 			{'LowLevelWindowStart':1,
	     		'LowLevelWindowEnd':5},
		np.array([100]*70 + [500] + [100]*294),
		100.,
		True
	),
	( 			{'LowLevelWindowStart':1,
	     		'LowLevelWindowEnd':5},
		np.array([300]*180 + [400]*155 + [100]*30),
		100.,
		False
	),
])
def test_last_year_low_within_window(EWR_info, levels, last_year_peak, expected_result):
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2013-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(levels, index=dates)
	result = evaluate_EWRs.last_year_low_within_window(last_year_peak, flows_series,  EWR_info)
	assert result == expected_result


@pytest.mark.parametrize("EWR_info,iteration,levels_data,event,all_events,all_no_events,total_event,expected_all_events,expected_event", [
	(
	 {'LevelThresholdMax': 5,
     'LevelThresholdMin': 3 },
     0,	
	 np.array([4]*1 +[0]*364 + [0]*365 + [0]*365 + [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012,7,1) , 4)],
	),
	(
	 {'LevelThresholdMax': 5,
	 'LevelThresholdMin': 5 },
     0,	
	 np.array([4]*2 +[0]*363 + [0]*365 + [0]*365 + [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	),
])
def test_coorong_check(EWR_info, iteration, levels_data, event, all_events,
			     all_no_events, total_event, expected_all_events, expected_event):
	'''
	1. Meet the level threshold
	2. Do not meet the level threshold
	
	'''
	# non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	levels_series = pd.Series(levels_data, index=dates)
	level_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	
	event, all_events = evaluate_EWRs.coorong_check(EWR_info, levels_series, event, all_events, 
										 level_date, water_years, iteration, total_event)
	
	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,levels_data,expected_all_events", [
	(
	{'LevelThresholdMin': 5 ,'LevelThresholdMax': 5 ,'Duration': 10},
	np.array([5]*2 +[0]*363 + [0]*365 + [0]*365 + [0]*366),
	{2012: [[(dt.date(2012,7,1) + dt.timedelta(days=i), 5) for i in range(2)]], 
	  2013: [], 
	  2014: [], 
	  2015: []}

	)
])
def test_coorong_level_calc(EWR_info, levels_data, expected_all_events):
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	levels = pd.Series(levels_data, index=dates)

	all_events  = evaluate_EWRs.coorong_level_calc(EWR_info, levels, water_years, dates, masked_dates)


	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
				assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,iteration,levels_data,event,all_events,all_no_events, expected_all_events, expected_event",[
	(
	{'LevelThresholdMax': 500,
		'LevelThresholdMin': 200,
		'PeakLevelWindowStart': 9,
		'PeakLevelWindowEnd':12,
		'LowLevelWindowStart':1,
		'LowLevelWindowEnd':5 },
     365,	
	 np.array( [400]*70 + [600] + [400]*115 + [220]*179 + 
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	{ 2012: [[(dt.date(2013, 7, 1), 600)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2013, 7, 1), 600)],
	)
])
def test_lower_lakes_level_check(EWR_info, iteration, levels_data, event, all_events,
			     all_no_events, expected_all_events, expected_event):

	# non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	levels_series = pd.Series(levels_data, index=dates)
	level_date = dates[iteration]

	event, all_events = evaluate_EWRs.lower_lakes_level_check(EWR_info, levels_series, event, all_events, level_date)
	
	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,levels_data,expected_all_events",[
	(
		{'LevelThresholdMax': 500,
		'LevelThresholdMin': 200,
		'PeakLevelWindowStart': 9,
		'PeakLevelWindowEnd':12,
		'LowLevelWindowStart':1,
		'LowLevelWindowEnd':5,
		 'Duration':10 },
	np.array([400]*70 + [600] + [400]*115 + [220]*179 + 
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012: [[(dt.date(2013, 6, 30), 600)]], 
	  2013: [], 
	  2014: [], 
	  2015: []}

	)
])
def test_lower_lakes_level_calc(EWR_info, levels_data, expected_all_events):

	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	levels = pd.Series(levels_data, index=dates)

	all_events  = evaluate_EWRs.lower_lakes_level_calc(EWR_info, levels, water_years, dates, masked_dates)

	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,iteration,flows_data,event,all_events,all_no_events,total_event,expected_all_events,expected_event",[
	(
	 {'WithinEventGapTolerance': 0 ,
      'FlowThresholdMin' : 70,
      'MaxLevelChange': 100,
      'DrawdownRate': 50,
	   'Duration':10 
    },
     0,	
	 np.array([6]*2 +[0]*363 + [0]*365 + [0]*365 + [0]*366),
	[],
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{2012:[],
	 2014:[],
	 2013: [], 
	 2015:[]},
	 0,
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],
	)
])
def test_flow_check_rise_fall(EWR_info, iteration, flows_data, event, all_events,
			     all_no_events, total_event, expected_all_events, expected_event):

	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	flow = flows_data[iteration]
	gap_track = 0
	
	event, all_events, _, _ = evaluate_EWRs.flow_check_rise_fall(EWR_info, iteration, flow, event, all_events, gap_track, 
               water_years, total_event, flow_date, flows_data)
	
	assert event == expected_event

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,flows_data,expected_all_events",[
	(
	   {'WithinEventGapTolerance': 0 ,
      'FlowThresholdMin' : 70,
      'MaxLevelChange': 100,
      'DrawdownRate': 50,
	   'Duration':10 
    },
	np.array([60]*60 + [71]*2 + [40]*303 +
			 [0]*365 + 
			 [0]*365 + 
			 [0]*366),
	{2012:[[(dt.date(2012,8,30) + dt.timedelta(days=i), 71) for i in range(2)]], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
	(
	   {'WithinEventGapTolerance': 0 ,
      'FlowThresholdMin' : 150,
      'MaxLevelChange': 10,
      'DrawdownRate': 5,
	   'Duration':10 
    },
	np.array([60]*55 + [60+11] + [60+11+11] + [60+11+11+11] + [60+11+11+11+11] + [60+11+11+11+11+11] + [150]*2 + [40]*303 +
			 [0]*365 + 
			 [0]*365 + 
			 [0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
	(
	   {'WithinEventGapTolerance': 0 ,
      'FlowThresholdMin' : 150,
      'MaxLevelChange': 10,
      'DrawdownRate': 5,
	   'Duration':10 
    },
	np.array([60]*55 + [60+9] + [60+9+9] + [60+9+9+9] + [60+9+9+9+9] + [60+9+9+9+9+9] +
	  					[150]*2 + 
						[60-6] + [60-6-6] + [60-6-6-6] + [60-6-6-6-6] + [60-6-6-6-6-6] + 
						[60+10+10+10+10+10]*298 +
			 [0]*365 + 
			 [0]*365 + 
			 [0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
])
def test_flow_calc_sa(EWR_info, flows_data, expected_all_events):
	"""
	1. pre event pass and and post event pass
	2. pre event fail
	3. pre event pass and post event fail
	"""
	
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	flow_series = pd.Series(flows_data, index=dates)

	all_events  = evaluate_EWRs.flow_calc_sa(EWR_info, flows_data, water_years, dates, masked_dates)
	
	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info, iteration, flows, all_events, ctf_state, expected_all_events, expected_ctf_state",[
	(
	 {
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     0,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [], 
		'in_event': False
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(1)]], 
		'in_event': True
	},
	),
	(
	 {
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     1,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(1)]], 
		'in_event': True
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(2)]], 
		'in_event': True
	},
	),
	(
	 {
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     15,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': True
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': False
	},
	),
	(
	 {
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 16,
	   'CtfThreshold': 1
    },
     15,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': True
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [], 
		'in_event': False
	},
	),
	(
	 {
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     25,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': False
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)],
			     [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(1)]], 
		'in_event': True
	},
	),
	(
	 {
       'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     40,	
	 np.array(  [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)],
			     [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': True
	},
	{ 2012: [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2012,7,16) + dt.timedelta(days=i), 5) for i in range(10)] +
			 [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]
	        ], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': False
	},
	),
	(
	 {
       'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     40,	
	 np.array(  [0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)],
			     [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': True
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': False
	},
	),
	(
	 {
       'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
     39,	
	 np.array(  [0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*14 + # second dry spell
				[6]*325 +		      
				[0]*365 + 
				[0]*365 + 
				[0]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)],
			     [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(14)]], 
		'in_event': True
	},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	{
	  'events': [[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)]], 
		'in_event': False
	},
	),
])
def test_flow_check_ctf(EWR_info, iteration, flows, all_events, ctf_state, expected_all_events, expected_ctf_state):
	"""
		1. Test starting a first dry spell event
		2. Test appending to a current dry spell event
		3. Test ending the first dry spell event with a dry spell meeting non_flow_spell duration
		4. Test ending the first dry spell event with a dry spell not meeting non_flow_spell duration
		5. Test starting the second dry spell event with a dry spell meeting non_flow_spell duration
		6. Test ending the second dry spell event evaluating an unsuccessful event Fish Dispersal
		7. Test ending the second dry spell event evaluating an successful event Fish Dispersal
		8. Test ending the second dry spell event second dry spell not meeting non_flow_spell duration
	"""
	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	
	all_events, ctf_state = evaluate_EWRs.flow_check_ctf(EWR_info, iteration, flows, all_events, water_years, flow_date, ctf_state)

	assert ctf_state == expected_ctf_state

	for year in all_events:
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]

@pytest.mark.parametrize("EWR_info,flows_data,expected_all_events",[
	(
 	{
      'FlowThresholdMin' : 20,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array(  [0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[2]*365 + 
				[2]*365 + 
				[2]*366),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
	(
 	{
      'FlowThresholdMin' : 21,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array(  [0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell
				[6]*325 +		      
				[2]*365 + 
				[2]*365 + 
				[2]*366),
	{2012:[
			[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2012,7,16) + dt.timedelta(days=i), 20) for i in range(10)] +
			 [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)]
	], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
	(
 	{
      'FlowThresholdMin' : 21,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array(  [0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell
				[20]*10 + # in between
				[0]*15 + # third dry spell
				[6]*300 +		      
				[2]*365 + 
				[2]*365 + 
				[2]*366),
	{2012:[
			[(dt.date(2012,7,1) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2012,7,16) + dt.timedelta(days=i), 20) for i in range(10)] +
			 [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)],
			 [(dt.date(2012,7,26) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2012,8,10) + dt.timedelta(days=i), 20) for i in range(10)] +
			 [(dt.date(2012,8,20) + dt.timedelta(days=i), 0) for i in range(15)]

	], 
	 2013:[], 
	 2014:[], 
	 2015:[]}
	
	),
		(
 	{
      'FlowThresholdMin' : 21,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array( 
				[6]*325 +
				[0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell		      
				[21]*365 + 
				[2]*365 + 
				[0]*365 +
                [3]*1                     
         ),
	{2012:[], 
	 2013:[
		     [(dt.date(2013,5,22) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2013,6,6) + dt.timedelta(days=i), 20) for i in range(10)] +
			 [(dt.date(2013,6,16) + dt.timedelta(days=i), 0) for i in range(15)]
	 ], 
	 2014:[], 
	 2015:[[(dt.date(2015,7,1) + dt.timedelta(days=i), 0) for i in range(365)]]}
	),
    (
 	{
      'FlowThresholdMin' : 21,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array( 
				[6]*325 +
				[0]*15 + # first dry spell
				[20]*10 + # in between
				[0]*15 + # second dry spell #1st event      
				[21]*365 + 
				[2]*365 +
				[0]*50 + #2nd event (2x non_flow_spell)
				[30]*4 + #2nd+notlongenough+3rd is its own 4th event
				[0]*50 + #3rd event (2x non_flow_spell)
				[2]*261 +
                [3]*1                     
         ),
	{2012:[], 
	 2013:[
		     [(dt.date(2013,5,22) + dt.timedelta(days=i), 0) for i in range(15)] +
		   	 [(dt.date(2013,6,6) + dt.timedelta(days=i), 20) for i in range(10)] +
			 [(dt.date(2013,6,16) + dt.timedelta(days=i), 0) for i in range(15)]
	 ], 
	 2014:[], 
	 2015:[
         [(dt.date(2015,7,1) + dt.timedelta(days=i), 0) for i in range(50)],
         [(dt.date(2015,8,24) + dt.timedelta(days=i), 0) for i in range(50)],
         [(dt.date(2015,7,1) + dt.timedelta(days=i), 0) for i in range(50)]+
         [(dt.date(2015,8,20) + dt.timedelta(days=i), 30) for i in range(4)]+
         [(dt.date(2015,8,24) + dt.timedelta(days=i), 0) for i in range(50)]
     ]}
	),
    ## 6th test for final day edge case
    (
 	{
      'FlowThresholdMin' : 21,
	   'Duration':5,
	   'MinSpell': 5,
	   'NonFlowSpell': 15,
	   'CtfThreshold': 1
    },
		 np.array( 
				[6]*325 +
				[5]*15 + 
				[20]*10 +
				[5]*15 +    
				[21]*365 + 
				[2]*365 +
				[5]*50 +
				[30]*4 +
				[5]*50 +
				[2]*211 +
				[3]*1  +
				[0]*50  #event we finish in
         ),
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[
         [(dt.date(2016,5,12) + dt.timedelta(days=i), 0) for i in range(49)]
     ]}        
	)
    
])
def test_flow_calc_check_ctf(EWR_info,flows_data,expected_all_events):
	'''
		1. Test a successful fish dispersal (DO NOT RECORD)
		2. Test a unsuccessful fish dispersal (RECORD)
		3. Test a consecutive unsuccessful fish dispersal (RECORD 2 overlapping events)
		4. Test a unsuccessful fish dispersal (RECORD) over a year boundary
		5. Test multiple overlapping events (RECORD ALL 3)
		6. Test final day is still an event edge case (RECORD)
	'''
	
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	flows = pd.Series(flows_data, index=dates)

	all_events  = evaluate_EWRs.flow_calc_check_ctf(EWR_info, flows_data, water_years, dates, masked_dates)

	for year in all_events:
		print('EVENT')
		print(all_events[year])
		print('EXPECTED')
		print(expected_all_events[year])
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info,iteration,flow,total_event,levels,event,event_state_in,event_state_out,all_events,expected_all_events,expected_event",
[
	({'VolumeThreshold': 80, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     5,
     20,
     0,	
	 np.array(		[4]*6 + [6]*1 + [5]*358 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[],
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(1)],	
	 ), 
	({'VolumeThreshold': 80, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     6,
     20,
     1,	
	 np.array(		[4]*6 + [6]*1 + [5]*358 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(1)],
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
    {"level_crossed_down": False ,
	 "level_crossed_up" : True},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(2)],	
	 ), 
	({'VolumeThreshold': 80, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     7,
     20,
     1,	
	 np.array(		[4]*6 + [6]*2 + [5]*357 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(2)],
    {"level_crossed_down": False ,
	 "level_crossed_up" : True},
    {"level_crossed_down": False ,
	 "level_crossed_up" : True},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(3)],	
	 ), 
	({'VolumeThreshold': 80, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     8,
     20,
     1,	
	 np.array(		[4]*6 + [6]*2 + [5]*357 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(3)],
    {"level_crossed_down": False ,
	 "level_crossed_up" : True},
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(4)]], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	 ), 
	({'VolumeThreshold': 100, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     8,
     20,
     1,	
	 np.array(		[4]*6 + [6]*2 + [4]*357 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(3)],
    {"level_crossed_down": False ,
	 "level_crossed_up" : True},
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	 ), 
	({'VolumeThreshold': 60, 'FlowThresholdMin': 15, 'FlowThresholdMax': 1000000, 'MinSpell': 0,
      'AccumulationPeriod': 10,'LevelThresholdMax': 5},
     8,
     0,
     1,	
	 np.array(		[4]*6 + [4]*2 + [4]*357 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 20) for i in range(3)],
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
    {"level_crossed_down": False ,
	 "level_crossed_up" : False},
	{2012:[], 
	 2013:[], 
	 2014:[], 
	 2015:[]},
	{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
	[],	
	 ), 
],)
def test_volume_level_check_bbr(EWR_info, iteration, flow, total_event, levels,event, event_state_in, event_state_out, all_events, expected_all_events, expected_event):
	"""Test Cases
	1. First iteration of an event i.e. meet the flow condition and at the iteration level still below the level at back lake.
	2. Second iteration of an ongoing event and the level crosses above the level threshold.
	3. Third iteration of an ongoing event and the still the level threshold event keep going
	4. Fourth iteration of an ongoing event and the level crosses below the level threshold and register the event.
	5. Fourth iteration of an ongoing event and the level crosses below the level threshold and not register the event because volume is below the target.
	6. Fourth iteration of an ongoing event and the level still below the level threshold but flow reach ctf zone. DO NOT register the event despite volume is on target level never achieved.
	"""
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_date = dates[iteration]
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	event, all_events, total_event, event_state = evaluate_EWRs.volume_level_check_bbr(EWR_info, iteration, flow, event,
	 all_events, water_years, total_event, flow_date, event_state_in, levels)

	assert event == expected_event

	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]

	assert event_state == event_state_out


@pytest.mark.parametrize("EWR_info,flows,levels,expected_all_events,expected_all_no_events",[
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 30, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'LevelThresholdMax': 120.746},
	   np.array(    [20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	   np.array([20]*10+[0]*355   + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	{2012: [], 2013: [], 2014: [], 2015: []}),
	
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 30, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 10, 'StartMonth':7, 'EndMonth':6 ,'LevelThresholdMax': 50.7},
	   np.array(    [20]*5+[40]*6 +[0]*354 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	   np.array(    [20]*5+[20]*3+[60]*2+[20]*5+[0]*340 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [[(dt.date(2012, 7, 6)+dt.timedelta(days=i), 40) for i in range(6)]],
		2013: [],
		2014: [],
		2015: []},
	{2012: [], 2013: [], 2014: [], 2015: []}),

	
	( {'VolumeThreshold': 120, 'FlowThresholdMin': 2, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 5, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0,'LevelThresholdMax': 50.7},
	   np.array(    [20]*7 +[0]*358 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	   np.array(    [20]*7+[60]*3+[20]*355 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	{2012: [], 2013: [], 2014: [], 2015: []}),

	( {'VolumeThreshold': 120, 'FlowThresholdMin': 2, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 5, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0,'LevelThresholdMax': 50.7},
	   np.array(    [20]*7 +[0]*358 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	   np.array(    [20]*7+[20]*3+[20]*355 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	{2012: [], 2013: [], 2014: [], 2015: []}),

	( {'VolumeThreshold': 100, 'FlowThresholdMin': 2, 'FlowThresholdMax': 1000000, 'MinSpell': 0, 'Duration': 0
            , 'AccumulationPeriod': 5, 'StartMonth':7, 'EndMonth':6 ,'WithinEventGapTolerance':0,'LevelThresholdMax': 50.7},
	   np.array(    [20]*7 +[0]*358 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	   np.array(    [20]*7+[20]*3+[20]*355 +
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	{2012: [], 2013: [], 2014: [], 2015: []}),

],)
def test_cumulative_calc_bbr(EWR_info, flows, levels, expected_all_events, expected_all_no_events):
	"""
	1. Not reaching the min flow condition
	2. Textbook - entering on flow and exiting on level drop (cross up and then then down)
	3. Achieving volume but not within the max accumulation period
	4. Level condition is not met and exit on ctf, meeting volume condition
	5. Level condition is not met and exit on ctf, NOT meeting volume condition

	"""
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	all_events  = evaluate_EWRs.cumulative_calc_bbr(EWR_info, flows, levels, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("event, EWR_info, expected_result",[
	(
	[(1,1),(1,1),(1,1),(1,10),(1,10),(1,10)],
	{"AccumulationPeriod":4, "VolumeThreshold":10},
	True
	),
	(
	[(1,1),(1,1),(1,1),(1,10),(1,10),(1,10)],
	{"AccumulationPeriod":3, "VolumeThreshold":10},
	False
	),
	(
	[(1,10),(1,10),(1,1),(1,1),(1,1),(1,1)],
	{"AccumulationPeriod":3, "VolumeThreshold":10},
	True
	),
	(
	[],
	{"AccumulationPeriod":3, "VolumeThreshold":10},
	False
	),
])
def test_achieved_min_volume(event, EWR_info, expected_result):
	result = evaluate_EWRs.achieved_min_volume(event, EWR_info)
	assert result == expected_result

	
@pytest.mark.parametrize("flow_date, flows, iteration, EWR_info, expected_results", [
	(
	pd.to_datetime('2023-05-24', format='%Y-%m-%d'),#pd.Period('2023-05-24', freq='D'),
	[1,1,3,4,5,6,7,1,1,1],
	6,
	{"LarvaeDaysSpell":1,"EggsDaysSpell":2},
	[(dt.date(2023, 5, 24), 7), 
	(dt.date(2023, 5, 25), 1),
	(dt.date(2023, 5, 26), 1)
	],
	),
])
def test_create_water_stability_event(flow_date, flows, iteration, EWR_info, expected_results):

	result = evaluate_EWRs.create_water_stability_event(flow_date, flows, iteration, EWR_info)
	assert result == expected_results


@pytest.mark.parametrize("levels, iteration, EWR_info, expected_result",[
	(
	[1,1,1,1,1,1],
	0,
	{'MaxLevelChange': 0.05, 'DrawdownRate': 0.05, 'EggsDaysSpell':3,'LarvaeDaysSpell':3},
	True
	),
	(
	[1,1.05,1.05,1.1,1,1],
	0,
	{'MaxLevelChange': 0.05, 'DrawdownRate': 0.05, 'EggsDaysSpell':3,'LarvaeDaysSpell':3},
	False
	),
	(
	[1,1.05,1,1,1,1],
	0,
	{'MaxLevelChange': 0.05, 'DrawdownRate': 0.05, 'EggsDaysSpell':3,'LarvaeDaysSpell':3},
	False
	),
])
def test_check_water_stability_level(levels, iteration, EWR_info, expected_result):
	
	result = evaluate_EWRs.check_water_stability_level(levels, iteration, EWR_info)
	assert result == expected_result

@pytest.mark.parametrize("flows, iteration, EWR_info, expected_result",[
	(
	[31,31,31,50,70,40],
	1,
	{'FlowThresholdMax': 80, 'FlowThresholdMin': 30, 'EggsDaysSpell':2,'LarvaeDaysSpell':3},
	True
	),
	(
	[31,31,31,80,70,40],
	1,
	{'FlowThresholdMax': 80, 'FlowThresholdMin': 30, 'EggsDaysSpell':2,'LarvaeDaysSpell':3},
	False
	),
])
def test_check_water_stability_flow(flows, iteration, EWR_info, expected_result):
	
	result = evaluate_EWRs.check_water_stability_flow(flows, iteration, EWR_info)
	assert result == expected_result

@pytest.mark.parametrize("EWR_info, iteration, flows, all_events, levels, expected_all_events",[
	(
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'EndMonth': 11
	},
	39,
	 np.array(      [71]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 9)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}, 
	),
])
def test_water_stability_check(EWR_info, iteration, flows, all_events, levels, expected_all_events):
	
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	flow_date = dates[iteration]
	
	all_events = evaluate_EWRs.water_stability_check(EWR_info, iteration, flows, all_events, water_years, flow_date, levels)

	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info, flows, levels, expected_all_events",[
	(   
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 12 
	},
	   np.array(    [0]*31 + [71]*10 + [0]*324 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
		    
	 np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 1)+dt.timedelta(days=i), 71) for i in range(9)], 
	    [(dt.date(2012, 8, 2)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 12 
	},
	   np.array(    [0]*31 + [71]*9 + [69]*1 + [0]*324 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
		    
	 np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 1)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 1,	
	  'StartMonth':8, 
	  'EndMonth' : 12 
	},
	   np.array(    [0]*31 + [71]*10 + [0]*324 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
		    
	 np.array(      [0]*31 + [1]*9 + [2]*1 + [0]*324 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 1)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 12 
	},
	   np.array(    [0]*31 + [71]*10 + [0]*2 + [71]*9 + [0]*313 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
		    
	 np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 1)+dt.timedelta(days=i), 71) for i in range(9)],
	    		[(dt.date(2012, 8, 2)+dt.timedelta(days=i), 71) for i in range(9)],
				[(dt.date(2012, 8, 13)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
	{
      'FlowThresholdMin': 70,
	  'FlowThresholdMax' : 120,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 9 
	},
	   np.array(    [0]*83 + [71]*10 + [0]*272 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366),
		    
	 np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 9, 22)+dt.timedelta(days=i), 71) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_water_stability_calc(EWR_info, flows, levels, expected_all_events):
	"""
	1. meeting 2 opportunity flow and level met and events are overlapping
	2. breaking flow the second event and fail
	3. breaking level the second event and fail
	4. meeting 3 opportunities flow and level met with a gap of 2 days
	5. meeting 2 opportunity but second one the last day is outside window
	"""

	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	
	all_events  = evaluate_EWRs.water_stability_calc(EWR_info, flows, levels,water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("current_date, window_end, days_forward, expected_result", [
    (dt.datetime(2023, 7, 4),  dt.datetime(2023, 7, 7), 3, True),
    (dt.datetime(2023, 7, 4),  dt.datetime(2023, 7, 10), 2, True),
    (dt.datetime(2023, 7, 4),  dt.datetime(2023, 7, 7), 10, False),
    (dt.datetime(2023, 7, 4),  dt.datetime(2023, 7, 4), 0, True),
    (dt.datetime(2023, 7, 4),  dt.datetime(2023, 7, 4), 1, True),
])
def test_is_date_in_window(current_date, window_end, days_forward, expected_result):
	result = evaluate_EWRs.is_date_in_window(current_date, window_end, days_forward)
	assert result == expected_result

@pytest.mark.parametrize("iteration_date, month_window_end, expected_result",[
	(
	dt.date(2023,12,23),
	2,
	dt.date(2024,2,29),
	),
	(
	dt.date(2023,1,23),
	2,
	dt.date(2023,2,28),
	),
	(
	dt.date(2023,1,23),
	12,
	dt.date(2023,12,31),
	),
	(
	dt.date(2012,9,23),
	9,
	dt.date(2012,9,30),
	),
])
def test_get_last_day_of_window(iteration_date, month_window_end, expected_result):
	result = evaluate_EWRs.get_last_day_of_window(iteration_date, month_window_end)
	assert result == expected_result

@pytest.mark.parametrize('levels, EWR_info, expected_results',[
	( [1,1,1],
      {"MaxLevelChange": 0.05},
      True
	),
	( [1,1.1,1],
      {"MaxLevelChange": 0.05},
      False
	),
	( [1,1.04,1.04],
      {"MaxLevelChange": 0.05},
      True
	),
	( [1,1.01,1.02,1.01,1.02,1.01],
      {"MaxLevelChange": 0.05},
      True
	),
])
def test_is_egg_phase_stable(levels, EWR_info, expected_results):
	result = evaluate_EWRs.is_egg_phase_stable(levels, EWR_info)
	assert result == expected_results

@pytest.mark.parametrize('levels, EWR_info, expected_results',[
	( [1,1,1],
      {"MaxLevelChange": 0.05},
      True
	),
	( [1,1.1,1],
      {"MaxLevelChange": 0.05},
      False
	),
	( [1,1.04,1.08,1.12],
      {"MaxLevelChange": 0.05},
      True
	),
	( [1,1.01,1.02,1.08,1.02,1.01],
      {"MaxLevelChange": 0.05},
      False
	),
])
def test_is_larva_phase_stable(levels, EWR_info, expected_results):
	result = evaluate_EWRs.is_larva_phase_stable(levels, EWR_info)
	assert result == expected_results


@pytest.mark.parametrize("levels, iteration, EWR_info, expected_result",[
	(
	[1,1,1,1,1.5,1.64],
	0,
	{'LevelThresholdMax': 1.65, 'LevelThresholdMin': 0, 'EggsDaysSpell':3,'LarvaeDaysSpell':3},
	True
	),
	(
	[1,1,1,1,1,1.7],
	0,
	{'LevelThresholdMax': 1.65, 'LevelThresholdMin': 0, 'EggsDaysSpell':3,'LarvaeDaysSpell':3},
	False
	),
])
def test_check_water_stability_height(levels, iteration, EWR_info, expected_result):
	
	result = evaluate_EWRs.check_water_stability_height(levels, iteration, EWR_info)
	assert result == expected_result


@pytest.mark.parametrize("EWR_info, iteration, all_events, levels, expected_all_events",[
	(
	{
      'LevelThresholdMin': 0,
	  'LevelThresholdMax' : 1.65,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'EndMonth': 11
	},
	39,
	{   2012: [],
		2013: [],
		2014: [],
		2015: []},
	np.array(      [1]*365 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 9)+dt.timedelta(days=i), 1) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}, 
	),
])
def test_water_stability_level_check(EWR_info, iteration, all_events, levels, expected_all_events):
	
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	flow_date = dates[iteration]
	
	all_events = evaluate_EWRs.water_stability_level_check(EWR_info, iteration, all_events, water_years, flow_date, levels)

	for year in all_events:
		assert len(all_events[year]) == len(expected_all_events[year])
		for i, event in enumerate(all_events[year]):
			assert event == expected_all_events[year][i]


@pytest.mark.parametrize("EWR_info, levels, expected_all_events",[
	(   
	{
      'LevelThresholdMin': .5,
	  'LevelThresholdMax' : 1.65,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 12 
	},	    
	 np.array(      [0]*31 + [1]*10 + [0]*324 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 8, 1)+dt.timedelta(days=i), 1) for i in range(9)], 
	    [(dt.date(2012, 8, 2)+dt.timedelta(days=i), 1) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
	{
      'LevelThresholdMin': .5,
	  'LevelThresholdMax' : 1.65,
	  'EggsDaysSpell': 3,
	  'LarvaeDaysSpell': 6,
	  'MaxLevelChange' : 0.05,
	  'DrawdownRate' : 0.05,
	  'MinSpell': 1,
	  'Duration': 0,	
	  'StartMonth':8, 
	  'EndMonth' : 9 
	},	    
	 np.array(      [0]*83 + [1]*10 + [0]*272 + 
                    [0]*365 + 
                    [0]*365 + 
                    [0]*366), 
	{   2012: [[(dt.date(2012, 9, 22)+dt.timedelta(days=i), 1) for i in range(9)]],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_water_stability_level_calc(EWR_info, levels, expected_all_events):
	"""
	1. meeting 2 opportunity flow and level met and events are overlapping
	2. meeting 2 opportunity but second one the last day is outside window
	"""

	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	
	all_events  = evaluate_EWRs.water_stability_level_calc(EWR_info, levels, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("flows_data, iteration_date, years_shift, max_flow",[
	(
	np.array([0]*364+[4]*1 + [0]*364+[3]*1 + [0]*364+[2]*1 + [0]*365+[1]*1),
	dt.date(2016,6,30), 
	1,
	1
	),
	(
	np.array([0]*364+[4]*1 + [0]*364+[3]*1 + [0]*364+[2]*1 + [0]*365+[1]*1),
	dt.date(2016,6,30), 
	2,
	2
	),
	(
	np.array([0]*364+[4]*1 + [0]*364+[3]*1 + [0]*364+[2]*1 + [0]*365+[1]*1),
	dt.date(2016,6,30), 
	3,
	3
	),
	(
	np.array([0]*364+[4]*1 + [0]*364+[3]*1 + [0]*364+[2]*1 + [0]*365+[1]*1),
	dt.date(2016,6,30), 
	4,
	4
	),
])
def test_filter_n_year_shift_flows(flows_data, iteration_date, years_shift, max_flow):
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows_data, index=dates)
	flows = evaluate_EWRs.filter_n_year_shift_flows(flows_series, iteration_date, years_shift)
	assert max(flows) == max_flow



@pytest.mark.parametrize("flows_data, iteration_date, expected_min_flow",[
	(
	np.array([0]*364+[300]*1 + [0]*364+[400]*1 + [0]*364+[400]*1 + [0]*365+[300]*1),
	dt.date(2016,6,30),
	300
	),
	(
	np.array([0]*364+[300]*1 + [0]*364+[400]*1 + [0]*364+[400]*1 + [0]*365+[300]*1),
	dt.date(2013,6,30),
	0
	),
])
def test_get_min_each_last_three_years_volume(flows_data, iteration_date, expected_min_flow):
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flows_series = pd.Series(flows_data, index=dates)
	min_flow = evaluate_EWRs.get_min_each_last_three_years_volume(flows_series, iteration_date)
	assert min_flow == expected_min_flow



def test_calculate_n_day_moving_average():

	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2012-07-16', '%Y-%m-%d'))
	df = pd.DataFrame(data={
		'44444':[5,10,5,10,5,10,5,10,5,10,5,10,5,10,5,10],
		'44443':[50,100,50,100,50,100,50,100,50,100,50,100,50,100,50,100]},
		 index=dates)
	
	expected_result = pd.DataFrame(data={
		'44444':[5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5,7.5],
		'44443':[50,75,75,75,75,75,75,75,75,75,75,75,75,75,75,75]},
		 index=dates)
	
	result = evaluate_EWRs.calculate_n_day_moving_average(df,2)

	assert result.to_dict() == expected_result.to_dict()


@pytest.mark.parametrize("EWR_info, expected_type",[
	(
	{ 'Code': "CLLMM1c_P"},
	'c'
	),
	(
	{ 'Code': "CLLMM1d"},
	'd'
	),
	(
	{ 'Code': "CLLMM1a_S"},
	'a'
	),
])
def test_what_cllmm_type(EWR_info, expected_type):
	result = evaluate_EWRs.what_cllmm_type(EWR_info)
	assert result == expected_type
	
@pytest.mark.parametrize("flows, thresholds, expected_result",[
	(
	[1,1,1,3,3,3,4,4,4,4,
     5,5,6,6,7,7,
	 8,8,
	 7,7,7,6,6,6,5,5,5,
	 4,4,4,
	 5,5,5,5,6,6,6,7,7,7,
	 8,8,9,10,10,11,12,14,13,10,8,
	 7,6],
	 (5,8),
	 {'first_threshold': [[5, 5, 6, 6, 7, 7], 
		       			  [7, 7, 7, 6, 6, 6, 5, 5, 5], 
						  [5, 5, 5, 5, 6, 6, 6, 7, 7, 7], 
						  [7, 6]], 
      'second_threshold': [[8, 8], 
			              [8, 8, 9, 10, 10, 11, 12, 14, 13, 10, 8]]}

	),
])
def test_flow_intervals(flows, thresholds, expected_result):
	result = evaluate_EWRs.flow_intervals_stepped(flows, thresholds)
	assert result == expected_result

def test_calculate_change_previous_day():
	flows = [1,1,1,3,3,3,6]
	result = evaluate_EWRs.calculate_change_previous_day(flows)
	assert result == [1.0, 1.0, 3.0, 1.0, 1.0, 2.0]


@pytest.mark.parametrize("flows, EWR_info, iteration, mode, expected_result",[
	(
		[500]*10 + [1000]*10 + [3000]*5 + [6000]*15,
		{
		  'RateOfRiseMax1': 2,
		  'RateOfRiseMax2': 2.7
		},
		30,
		'backwards_stepped',
		False
	),
	(
		[500]*10 + [1000]*10 + [2000]*5 + [5000]*1 + [13501]*5,
		{
		  'RateOfRiseMax1': 2,
		  'RateOfRiseMax2': 2.7
		},
		30,
		'backwards_stepped',
		False
	),
	(
		[500]*5 + [1000]*5 + [1800]*5 + [3000]*5 + [4000]*5 + [5000]*5 + [6000]*5,
		{
		  'RateOfRiseMax1': 2,
		  'RateOfRiseMax2': 2.7
		},
		30,
		'backwards_stepped',
		True
	),
	(
		 [1000]*10 + [1800]*5 + [3000]*5 + [4000]*5 + [5000]*5 + [6000]*5,
		{'rate_of_rise_stage': 2},
		30,
		'backwards',
		True
	),
	(
		 [6000]*10 + [5000]*5 + [4000]*5 + [4000]*5 + [3500]*5 + [3000]*5,
		{'rate_of_fall_stage': .8},
		1,
		'forwards',
		True
	),
	(
		[1000]*2 + [700]*1 + [1000]*10 + [1800]*5 + [3000]*5 + [4000]*5 + [5000]*5 ,
		{'rate_of_fall_stage': .8},
		1,
		'forwards',
		False
	),
])
def test_check_period_flow_change_stepped(flows, EWR_info, iteration, mode, expected_result):
	result = evaluate_EWRs.check_period_flow_change_stepped(flows, EWR_info, iteration, mode)
	assert result == expected_result 

@pytest.mark.parametrize("EWR_info, flows, expected_all_events",[
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1, 2.1, 4.45] + [1000,2001, 3000, 4000, 5000, 15000] + [1000]*356 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [[(dt.date(2012, 7, 4), 1000.0), (dt.date(2012, 7, 5), 2001.0)],
				[(dt.date(2012, 7, 9), 15000.0)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1, 2.1, 4.45] + [900,1500, 3000, 4000, 5000] + [1000]*357 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_rate_rise_flow_calc(EWR_info, flows, expected_all_events):
    # non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()

	all_events  = evaluate_EWRs.rate_rise_flow_calc(EWR_info, flows, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info, iteration, event, all_events, total_event, flows_data, expected_all_events,expected_event",[
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'WithinEventGapTolerance': 0},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000,2001,4002,8004,6000] + [5000] *360 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		[(dt.date(2012, 7, 2), 2001)],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'WithinEventGapTolerance': 0},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000,2000,4000,8000,6000] + [5000] *360 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		[],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'WithinEventGapTolerance': 0},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [5000,13501,4000,8000,6000] + [5000] *360 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		[(dt.date(2012, 7, 2), 13501)],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'WithinEventGapTolerance': 0},
		3,
		[(dt.date(2012, 7, 2), 2001),(dt.date(2012, 7, 3), 4002)],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000,2001,4002,8000,6000] + [5000] *360 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [[(dt.date(2012, 7, 2), 2001),(dt.date(2012, 7, 3), 4002)]], 
		2013: [], 
		2014: [], 
		2015: []},
		[],
	),
])
def test_rate_rise_flow_check(EWR_info, iteration, event, all_events, total_event, flows_data, expected_all_events,expected_event):

	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_series = pd.Series(flows_data, index=dates)
	flow_date = dates[iteration]
	gap_track = 0

	event, all_events, _, _ = evaluate_EWRs.rate_rise_flow_check(EWR_info, iteration, event, all_events, gap_track, water_years, total_event, flow_date, flows_data)

	assert event == expected_event
	assert all_events == expected_all_events


@pytest.mark.parametrize("EWR_info, flows, expected_all_events",[
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array(    [35,30] + [30]*363 + 
				  [30]*365 +
				  [30]*365 + 
				  [30]*366), 
	{   2012: [],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array(    [40,30,41,30] + [30]*361 + 
				  [30]*365 +
				  [30]*365 + 
				  [30]*366), 
	{   2012: [[(dt.date(2012, 7, 2), 30)],[(dt.date(2012, 7, 4), 30)]],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_rate_fall_flow_calc(EWR_info, flows, expected_all_events):
	  # non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()

	all_events  = evaluate_EWRs.rate_fall_flow_calc(EWR_info, flows, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info, iteration, event, all_events, total_event, flows_data, expected_all_events,expected_event",[
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000, 700] + [700]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[(dt.date(2012, 7, 2), 700)],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000, 800] + [700]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0},
		2,
		[(dt.date(2012, 7, 2), 700)],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1000, 700, 700] + [700]*362 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [[(dt.date(2012, 7, 2), 700)]], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
])
def test_rate_fall_flow_check(EWR_info, iteration, event, all_events, total_event, flows_data, expected_all_events,expected_event):
	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	flow_series = pd.Series(flows_data, index=dates)
	flow_date = dates[iteration]
	gap_track = 0

	event, all_events, _, _ = evaluate_EWRs.rate_fall_flow_check(EWR_info, iteration, event, all_events, gap_track, water_years, total_event, flow_date, flows_data)

	assert event == expected_event
	assert all_events == expected_all_events


@pytest.mark.parametrize("EWR_info, levels, expected_all_events",[
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1, 1, 1 ] + [0]*362 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1, 1.39, 1.8 ] + [0]*362 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [[(dt.date(2012, 7, 2), 1.39), (dt.date(2012, 7, 3), 1.8)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1, 1.39, 1.8, 1, 1.39, 1.8 ] + [0]*359 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [[(dt.date(2012, 7, 2), 1.39), (dt.date(2012, 7, 3), 1.8)], [(dt.date(2012, 7, 5), 1.39), (dt.date(2012, 7, 6), 1.8)]],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_rate_rise_level_calc(EWR_info, levels, expected_all_events):
	
	# non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()

	all_events  = evaluate_EWRs.rate_rise_level_calc(EWR_info, levels, water_years, dates, masked_dates)

	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info, iteration, event, all_events, total_event, levels_data, expected_all_events,expected_event",[
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1, 1.39] + [0]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[(dt.date(2012, 7, 2), 1.39)],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38},
		2,
		[(dt.date(2012, 7, 2), 1.39)],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1, 1.3] + [0]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [[(dt.date(2012, 7, 2), 1.39)]], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1, 1.3] + [0]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
])
def test_rate_rise_level_check(EWR_info, iteration, event, all_events, total_event, levels_data, expected_all_events,expected_event):
	
	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	level_series = pd.Series(levels_data, index=dates)
	flow_date = dates[iteration]
	gap_track = 0

	event, all_events, _, _ = evaluate_EWRs.rate_rise_level_check(EWR_info, iteration, event, all_events, gap_track, water_years, total_event, flow_date, levels_data)

	assert event == expected_event
	assert all_events == expected_all_events

@pytest.mark.parametrize("EWR_info, levels, expected_all_events",[
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array( [1.22, 1, .77 ] + [0]*362 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [[(dt.date(2012, 7, 2), 1.0), (dt.date(2012, 7, 3), 0.77), (dt.date(2012, 7, 4), 0.0)]],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array(    [0]*365 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366), 
	{   2012: [],
		2013: [],
		2014: [],
		2015: []}
	),
	(   
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21,
		  'Duration': 1},	    
	 np.array(    [1,1] +[1]*363 + 
				  [1]*365 +
				  [1]*365 + 
				  [1]*366), 
	{   2012: [],
		2013: [],
		2014: [],
		2015: []}
	),
])
def test_rate_fall_level_calc(EWR_info, levels, expected_all_events):

	# non changing variable
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	masked_dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))#.to_period()

	all_events  = evaluate_EWRs.rate_fall_level_calc(EWR_info, levels, water_years, dates, masked_dates)

	assert all_events == expected_all_events



	
@pytest.mark.parametrize("EWR_info, iteration, event, all_events, total_event, levels_data, expected_all_events,expected_event",[
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1.22, 1] + [0]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[(dt.date(2012, 7, 2), 1)],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21},
		1,
		[],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1.20, 1] + [0]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
	(
		{'RateOfRiseThreshold2':5000,
          'RateOfRiseMax2':2.7,
		  'RateOfRiseMax1':2.,
		  'RateOfRiseThreshold1':1000,
		  'RateOfFallMin': 0.8,
		  'WithinEventGapTolerance': 0,
		  'RateOfRiseRiverLevel': 0.38,
		  'RateOfFallRiverLevel': 0.21},
		2,
		[(dt.date(2012, 7, 2), 1)],
		{ 2012: [], 
		2013: [], 
		2014: [], 
		2015: []},
		0,
		np.array( [1.22, 1] + [1]*363 + 
				  [0]*365 +
				  [0]*365 + 
				  [0]*366),
		{ 2012: [[(dt.date(2012, 7, 2), 1)]], 
			2013: [], 
			2014: [], 
			2015: []},
		[],
	),
])
def test_rate_fall_level_check(EWR_info, iteration, event, all_events, total_event, levels_data, expected_all_events,expected_event):
	# non changing variable
	water_years = np.array([2012]*365 + [2013]*365 + [2014]*365 + [2015]*366)
	dates = pd.date_range(start= dt.datetime.strptime('2012-07-01', '%Y-%m-%d'), end = dt.datetime.strptime('2016-06-30', '%Y-%m-%d'))
	level_series = pd.Series(levels_data, index=dates)
	flow_date = dates[iteration]
	gap_track = 0

	event, all_events, _, _ = evaluate_EWRs.rate_fall_level_check(EWR_info, iteration, event, all_events, gap_track, water_years, total_event, flow_date, levels_data)

	assert event == expected_event
	assert all_events == expected_all_events

@pytest.mark.parametrize("test_id, ewr_key, expected_result", [
	( 
		'test case 1', 'IC2_S-single-F', 'flow_handle'
	)
	,
	
	( 
		'test case 2', 'XXXXXX-single-L', 'unknown'
	)
])
def test_find_function(test_id, ewr_key, expected_result, ewr_calc_config):
	result = evaluate_EWRs.find_function(ewr_key, ewr_calc_config)
	assert result == expected_result, f"{test_id} failed"


@pytest.mark.parametrize("flows, iteration, ctf_state,expected_flows",[
	(
		[0]*15 + # first dry spell
		[5]*10 + # in between
		[0]*15 + # second dry spell
		[6]*30,
		40,
		{
			'events':[
						[(dt.date(2020,1,1) + dt.timedelta(days=i), 0)  for i in range(15)], # first dry spell
						[(dt.date(2020,1,26) + dt.timedelta(days=i), 0)  for i in range(15)]  # second dry spell
					 ], 
		'in_event': False
		},
		[5]*10
	)
])
def test_get_flows_in_between_dry_spells(flows, iteration, ctf_state,expected_flows):
	result = evaluate_EWRs.get_flows_in_between_dry_spells(flows, iteration, ctf_state)
	assert result == expected_flows

@pytest.mark.parametrize("flows, iteration, ctf_state, expected_event",[
	(
	   flows := [0]*15 + # first dry spell
				[5]*10 + # in between
				[0]*15 + # second dry spell
				[6]*30,
		40,
		{
			'events':[
						[(dt.date(2020,1,1) + dt.timedelta(days=i), 0)  for i in range(15)], # first dry spell
						[(dt.date(2020,1,26) + dt.timedelta(days=i), 0)  for i in range(15)]  # second dry spell
					 ], 
		'in_event': False
		},
		[(dt.date(2020,1,1) + dt.timedelta(days=i), flow)  for i, flow in zip(range(40), flows[:40]) ]
	)
])
def test_get_full_failed_event(flows, iteration, ctf_state, expected_event):
	result = evaluate_EWRs.get_full_failed_event(flows, iteration, ctf_state)
	assert result == expected_event


@pytest.mark.parametrize("EWR_info, flows, expected_events",[
	(
		{
		 'FlowThresholdMin': 6.
		},
		[2,2,2,8,8,8,8,6,6,5,5,4,4,4,3,3,5,5,6,6,6,7,7,7,7,8,8,8,9],
		[[8, 8, 8, 8, 6, 6], [6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9]]
	),
	(
		{
		 'FlowThresholdMin': 20.
		},
		[2,2,2,8,8,8,8,6,6,5,5,4,4,4,3,3,5,5,6,6,6,7,7,7,7,8,8,8,9],
		[]
	),
])

def test_get_threshold_events(EWR_info, flows, expected_events):
	result = evaluate_EWRs.get_threshold_events(EWR_info, flows)
	assert result == expected_events



_IDX_2020 = pd.date_range(start="01/01/2020", end="01/10/2020", freq="D")
_DATES_2020 = _IDX_2020.date

_IDX_2019 = pd.date_range(start="01/01/2019", end="01/10/2019", freq="D")
_DATES_2019 = _IDX_2019.date

_DF_F_2020 = {
	'Date': _IDX_2020,
	'flow_timeseries': np.random.default_rng(42).integers(10, 500, size=10)
}

@pytest.mark.parametrize(
	"""
	df_F,
	df_F_index,
	initial_date_cache,
	expected_date_cache,
	expected_dates
	""",
	[
		# 1. date cache initialises when it is None
		(
			
			_DF_F_2020,
			_IDX_2020,
			{
				'index': None,
				'dates': None,
				'windows': {}
			},
			{
				'index': _IDX_2020,
				'dates': _DATES_2020,
				'windows': {}
			},
			_DATES_2020
		),
		# 2. date cache is not replaced when it already matches df_F.index
		(
			
			_DF_F_2020,
			_IDX_2020,
			{
				'index': _IDX_2020,
				'dates': _DATES_2020,
				'windows': {'existing_window': [0, 1, 1, 0]}
			},
			{
				'index': _IDX_2020,
				'dates': _DATES_2020,
				'windows': {'existing_window': [0, 1, 1, 0]}
			},
			_DATES_2020
		),
		# 3. date cache is updated when it does not match df_F.index
		(
			
			_DF_F_2020,
			_IDX_2020,
			{
				'index': _IDX_2019,
				'dates': _DATES_2019,
				'windows': {'stale_window': [1, 0, 1, 0]}
			},
			{
				'index': _IDX_2020,
				'dates': _DATES_2020,
				'windows': {}
			},
			_DATES_2020
		),
	],
	
	ids=[
		'cache_none_initialises',
		'cache_matching_not_replaced',
		'cache_mismatch_updated'
	]
)

def test_get_date_cache(
		df_F,
		df_F_index,
		initial_date_cache,
		expected_date_cache,
		expected_dates
):
	"""
	1. test that date cache initiates if it is None
	2. test that date cache is not replaced if it is not None
	3. test that if date cache is not matching DF_F.index then date cache is updated
	"""

	test_dates = evaluate_EWRs._get_date_cache(
		df_F_index,
		initial_date_cache
	)

	# returned dates
	assert np.array_equal(test_dates, expected_dates), 'dates object does not match expected dates'

	# cache index
	assert initial_date_cache['index'] is not None, 'date cache index was not set'
	assert np.array_equal(initial_date_cache['index'], expected_date_cache['index']), 'date cache index does not match expected index'

	# cache dates
	assert np.array_equal(initial_date_cache['dates'], expected_date_cache['dates']), 'date cache dates do not match expected dates'

	# cache windows
	assert np.array_equal(initial_date_cache['windows'], expected_date_cache['windows']), 'date cache windows do not match expected windows'

@pytest.mark.parametrize(
    "test_pu, test_gauge, ewrs, df_F, expected_flows",
    [
        (
            "PU_0000251",
            "423001",
            ["WL4"],
            {
                "423001": [1, 2, 3, 4, 5, 6],
                "423002": [6, 5, 4, 3, 2, 1]
            },
            [7, 7, 7, 7, 7, 7]
        ),
        (
            "PU_0000251",
            "423001",
            ["WL4"],
            {
                "423001": [1, 2, 3, 4, 5, 6]
            },
            [1, 2, 3, 4, 5, 6]
        ),
        (
            "PU_0000251",
            "423001",
            ["WL4", "WL3"],
            {
                "423001": [1, 2, 3, 4, 5, 6],
                "423002": [1, 2, 3, 4, 5, 6],
                "425012": [1, 2, 3, 4, 5, 6]
            },
            None
        ),
    ],
    ids=[
        "second_gauge_found",
        "second_gauge_not_found",
        "ValueError_more_than_one_second_gauge"
    ]
)


def test_generate_multigauge_flow_timeseries(
    test_pu,
    test_gauge,
    ewrs,
    df_F,
    expected_flows,
    request,
    capsys
):
    """
    1. Test that second gauge is found and flows are summed.
    2. Test that second gauge is not found and warning is printed.
    3. Test that different second gauges raise ValueError.
    """

    EWR_table = data_inputs.get_EWR_table()

    df_F = pd.DataFrame(df_F)

    if request.node.callspec.id == "second_gauge_not_found":

        test_flows = evaluate_EWRs._generate_multigauge_flow_timeseries(
            test_pu, test_gauge, ewrs, EWR_table, df_F
        )

        captured = capsys.readouterr()
        assert "has not been able to find the flow data" in captured.out

    elif request.node.callspec.id == "ValueError_more_than_one_second_gauge":

        EWR_table = EWR_table.copy()

        EWR_table.loc[
            (EWR_table['PlanningUnitID'] == test_pu)
            & (EWR_table['Code'] == "WL3"),
            "Multigauge"
        ] = "425012"

        with pytest.raises(ValueError):
            evaluate_EWRs._generate_multigauge_flow_timeseries(
                test_pu, test_gauge, ewrs, EWR_table, df_F
            )

        return

    else:
        test_flows = evaluate_EWRs._generate_multigauge_flow_timeseries(
            test_pu, test_gauge, ewrs, EWR_table, df_F
        )

    assert np.array_equal(test_flows, expected_flows), "flows do not match expected flows"


# @pytest.mark.skip(reason="Incomplete test: parameter cases and expected results not supplied")
# def test_create_window_threshold_gap_indices(
# 	test_pu,
# 	test_gauge,
# 	test_ewrs,
# 	test_EWR_table,
# 	test_pull,
# 	test_df_F,
# 	expected_thresholds,
# 	expected_window_masks,
# 	expected_window_water_years,
# 	expected_EWR_lookup	
# ):
# 	"""
# 	1. 
# 	"""
	
	