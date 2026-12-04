from pmlb import fetch_data

# Returns NumPy arrays
adult_X, adult_y = fetch_data('1595_poker', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1191_BNG_pbc', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1196_BNG_pharynx', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('215_2dplanes', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('344_mv', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('564_fried', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1193_BNG_lowbwt', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('537_houses', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1199_BNG_echoMonths', return_X_y=True, local_cache_dir='../datasets/')
print('Dataset saved')

