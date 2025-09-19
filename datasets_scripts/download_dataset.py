from pmlb import fetch_data

# Returns NumPy arrays
adult_X, adult_y = fetch_data('1595_poker', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1191_BNG_pbc', return_X_y=True, local_cache_dir='../datasets/')
adult_X, adult_y = fetch_data('1196_BNG_pharynx', return_X_y=True, local_cache_dir='../datasets/')
print('Dataset saved')

