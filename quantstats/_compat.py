#!/usr/bin/env python
"""
Compatibility layer for pandas/numpy versions
Handles version differences and deprecated functionality

This module provides a unified interface for working with different versions of pandas
and numpy, ensuring that quantstats functions work consistently across various
dependency versions. It handles deprecated functionality and version-specific changes.
"""

import re
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import yfinance as yf
from packaging import version

# Version detection - Parse version strings to enable version comparisons
PANDAS_VERSION = version.parse(pd.__version__)
NUMPY_VERSION = version.parse(np.__version__)

# Frequency alias mapping for pandas compatibility
# Starting from pandas 2.2.0, frequency aliases changed to be more explicit
# M -> ME (Month End), BM -> BME (Business Month End), Q -> QE (Quarter End),
# BQ -> BQE (Business Quarter End), A/Y -> YE (Year End),
# BA/BY -> BYE (Business Year End), SM -> SME (Semi-Month End)
_HAS_EXPLICIT_ALIASES = version.parse("2.2.0") <= PANDAS_VERSION

_EXPLICIT_FREQUENCY_ALIASES: dict[str, str] = {
    "M": "ME",
    "BM": "BME",
    "CBM": "CBME",
    "Q": "QE",
    "BQ": "BQE",
    "A": "YE",
    "Y": "YE",
    "BA": "BYE",
    "BY": "BYE",
    "SM": "SME",
    "ME": "ME",
    "BME": "BME",
    "CBME": "CBME",
    "QE": "QE",
    "BQE": "BQE",
    "YE": "YE",
    "BYE": "BYE",
    "SME": "SME",
}

# The mapping also has to work in the other direction. Most of the
# codebase spells these the pandas 2.2 way already, and passing "ME" to a
# pandas older than 2.2 raises "Invalid frequency: ME".
_LEGACY_FREQUENCY_ALIASES: dict[str, str] = {
    "M": "M",
    "BM": "BM",
    "CBM": "CBM",
    "Q": "Q",
    "BQ": "BQ",
    "A": "A",
    "Y": "Y",
    "BA": "BA",
    "BY": "BY",
    "SM": "SM",
    "ME": "M",
    "BME": "BM",
    "CBME": "CBM",
    "QE": "Q",
    "BQE": "BQ",
    "YE": "Y",
    "BYE": "BY",
    "SME": "SM",
}

# In pandas < 2.2, anchored year-end and business-year-end offsets use the
# canonical "A" / "BA" prefixes ("Y" and "BY" are bare aliases only).
_LEGACY_ANCHORED_OVERRIDES: dict[str, str] = {
    "Y": "A",
    "YE": "A",
    "BY": "BA",
    "BYE": "BA",
}

FREQUENCY_ALIASES: dict[str, str] = dict(
    _EXPLICIT_FREQUENCY_ALIASES if _HAS_EXPLICIT_ALIASES else _LEGACY_FREQUENCY_ALIASES
)

_MONTH_ANCHORS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"
_FREQ_ALIAS_RE = re.compile(
    rf"^(?P<prefix>[+-]?\d+)?(?:"
    rf"(?P<month_base>CBME|CBM|BME|BM|ME|M)"
    rf"|(?P<anchored_base>BQE|BYE|BQ|BA|BY|QE|YE|Q|A|Y)(?P<month_anchor>-(?:{_MONTH_ANCHORS}))?"
    rf"|(?P<semi_base>SME|SM)(?P<day_anchor>-\d+)?"
    rf")$"
)


def get_frequency_alias(freq: str) -> str:
    """
    Get the correct frequency alias for current pandas version.

    This function maps frequency strings (including optional numeric prefixes,
    business-end aliases, and anchored variants) between legacy pandas (< 2.2)
    and explicit pandas (>= 2.2) conventions.

    Parameters
    ----------
    freq : str
        The frequency string (e.g., 'M', '1M', '2Q', 'BM', 'BY', 'Q-DEC')

    Returns
    -------
    str
        The appropriate frequency alias for the current pandas version

    Examples
    --------
    >>> get_frequency_alias('M')  # Returns 'ME' in pandas 2.2.0+, 'M' in older versions
    >>> get_frequency_alias('2Q')  # Returns '2QE' in pandas 2.2.0+, '2Q' in older versions
    >>> get_frequency_alias('D')  # Returns 'D' (unchanged)
    """
    if not isinstance(freq, str):
        return freq

    match = _FREQ_ALIAS_RE.match(freq.strip())
    if match is None:
        return freq

    prefix = match.group("prefix") or ""
    base = (
        match.group("month_base")
        or match.group("anchored_base")
        or match.group("semi_base")
    )
    if base is None:
        return freq
    anchor = match.group("month_anchor") or match.group("day_anchor") or ""

    if _HAS_EXPLICIT_ALIASES:
        mapped = _EXPLICIT_FREQUENCY_ALIASES[base]
    elif anchor and base in _LEGACY_ANCHORED_OVERRIDES:
        mapped = _LEGACY_ANCHORED_OVERRIDES[base]
    else:
        mapped = _LEGACY_FREQUENCY_ALIASES[base]

    return f"{prefix}{mapped}{anchor}"


def normalize_timezone(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    Normalize timezone information for consistent comparisons.

    If data has timezone info, converts to UTC then removes timezone info.
    This ensures all data can be compared regardless of original timezone.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        Time series data with DatetimeIndex

    Returns
    -------
    pd.Series or pd.DataFrame
        Data with timezone-naive DatetimeIndex
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        return data

    # If timezone aware, convert to UTC then make naive
    if data.index.tz is not None:
        result = data.copy()
        result.index = result.index.tz_convert("UTC").tz_localize(None)
        return result

    # Already timezone naive, return as is
    return data


def safe_resample(
    data: pd.Series | pd.DataFrame,
    freq: str,
    func_name: str | Callable | None = None,
    **kwargs,
):
    """
    Safe resample operation that works with all pandas versions.

    This function handles the resampling of time series data using the correct
    frequency aliases and aggregation methods that are compatible across
    different pandas versions. It also normalizes timezones to ensure
    consistent comparisons.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        The time series data to resample
    freq : str
        The frequency to resample to (e.g., 'M', 'Q', 'A', 'D')
    func_name : str or callable, optional
        The aggregation function to apply. Can be a string name like 'sum',
        'mean', 'std', etc., or a callable function
    **kwargs
        Additional arguments passed to the aggregation function

    Returns
    -------
    pd.Series or pd.DataFrame
        The resampled data with the specified frequency and aggregation,
        with timezone normalized to UTC if present, or naive if not

    Examples
    --------
    >>> safe_resample(data, 'M', 'sum')  # Monthly sum aggregation
    >>> safe_resample(data, 'Q', 'mean')  # Quarterly mean aggregation
    """
    # Convert frequency to the appropriate alias for current pandas version
    freq_alias = get_frequency_alias(freq)

    # Create the resampler object using the correct frequency
    resampler = data.resample(freq_alias)

    # If no aggregation function specified, return the resampler object
    if func_name is None:
        return resampler

    # Handle string function names with explicit method calls
    # This approach avoids deprecation warnings and ensures compatibility
    result = None
    if isinstance(func_name, str):
        # Map common aggregation functions to their pandas methods
        if func_name == "sum":
            result = resampler.sum(**kwargs)
        elif func_name == "mean":
            result = resampler.mean(**kwargs)
        elif func_name == "std":
            result = resampler.std(**kwargs)
        elif func_name == "count":
            result = resampler.count(**kwargs)
        elif func_name == "min":
            result = resampler.min(**kwargs)
        elif func_name == "max":
            result = resampler.max(**kwargs)
        elif func_name == "first":
            result = resampler.first(**kwargs)
        elif func_name == "last":
            result = resampler.last(**kwargs)
        else:
            # Try to find the method on the resampler object
            if hasattr(resampler, func_name):
                result = getattr(resampler, func_name)(**kwargs)
            else:
                # Fallback to apply for custom string functions
                result = resampler.apply(func_name, **kwargs)
    else:
        # For callable functions, use apply method
        # Suppress FutureWarning about callable usage - our use is intentional
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=FutureWarning, message=".*callable.*"
            )
            result = resampler.apply(func_name, **kwargs)

    # Normalize timezone to ensure consistent comparisons
    return normalize_timezone(result)


def safe_concat(
    objs: list[pd.Series | pd.DataFrame],
    axis: int = 0,
    ignore_index: bool = False,
    sort: bool = False,
    **kwargs,
) -> pd.Series | pd.DataFrame:
    """
    Safe concatenation that handles pandas version differences.

    This function provides a wrapper around pd.concat with consistent parameters.

    Parameters
    ----------
    objs : list of pd.Series or pd.DataFrame
        Objects to concatenate along the specified axis
    axis : int, default 0
        Axis to concatenate along. 0 for rows, 1 for columns
    ignore_index : bool, default False
        Whether to ignore the index and create a new default integer index
    sort : bool, default False
        Whether to sort the result
    **kwargs
        Additional arguments passed to pd.concat

    Returns
    -------
    pd.Series or pd.DataFrame
        The concatenated result

    Examples
    --------
    >>> safe_concat([df1, df2])  # Concatenate along rows
    >>> safe_concat([df1, df2], axis=1)  # Concatenate along columns
    """
    # Perform the concatenation with sort parameter (available in pandas 2.0+)
    return pd.concat(objs, axis=axis, ignore_index=ignore_index, sort=sort, **kwargs)  # type: ignore[arg-type]


def safe_append(
    df: pd.DataFrame,
    other: pd.DataFrame | pd.Series,
    ignore_index: bool = False,
    sort: bool = False,
) -> pd.DataFrame:
    """
    Safe append operation using pd.concat.

    DataFrame.append() was removed in pandas 2.0.0. This function provides
    a unified interface using pd.concat.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to append to (base DataFrame)
    other : pd.DataFrame or pd.Series
        The data to append to the base DataFrame
    ignore_index : bool, default False
        Whether to ignore the index and create a new default integer index
    sort : bool, default False
        Whether to sort the result by columns

    Returns
    -------
    pd.DataFrame
        The result of the append operation

    Examples
    --------
    >>> safe_append(df, new_row)  # Append a new row
    >>> safe_append(df, other_df, ignore_index=True)  # Append and reset index
    """
    # Use concat (append was removed in pandas 2.0)
    result = safe_concat([df, other], ignore_index=ignore_index, sort=sort)
    # Ensure we return a DataFrame
    if isinstance(result, pd.DataFrame):
        return result
    elif isinstance(result, pd.Series):
        return pd.DataFrame([result])
    else:
        return pd.DataFrame(result)


def safe_frequency_conversion(
    data: pd.Series | pd.DataFrame, freq: str
) -> pd.Series | pd.DataFrame:
    """
    Safe frequency conversion for time series data.

    This function converts time series data to a specified frequency using
    the most appropriate method available in the current pandas version.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        Time series data with a datetime index
    freq : str
        Target frequency (e.g., 'D', 'M', 'Q', 'A')

    Returns
    -------
    pd.Series or pd.DataFrame
        Data with converted frequency

    Examples
    --------
    >>> safe_frequency_conversion(data, 'M')  # Convert to monthly frequency
    >>> safe_frequency_conversion(data, 'D')  # Convert to daily frequency
    """
    # Get the appropriate frequency alias for current pandas version
    freq_alias = get_frequency_alias(freq)

    # Handle different methods for frequency conversion
    if hasattr(data, "asfreq"):
        # Use asfreq if available (most direct method)
        return data.asfreq(freq_alias)
    else:
        # Fallback to resampling with 'last' aggregation
        # This preserves the last value in each period
        return safe_resample(data, freq_alias, "last")


def handle_pandas_warnings():
    """
    Context manager to handle pandas warnings appropriately.

    This function returns a context manager that can be used to suppress
    or handle pandas warnings in a controlled manner. Useful for managing
    deprecation warnings when working with multiple pandas versions.

    Returns
    -------
    warnings.catch_warnings
        A context manager for handling warnings

    Examples
    --------
    >>> with handle_pandas_warnings():
    ...     # Code that might generate pandas warnings
    ...     pass
    """
    # Return the warnings context manager for flexible warning handling
    return warnings.catch_warnings()


# Pandas accessor compatibility functions
def get_datetime_accessor(series: pd.Series):
    """
    Get datetime accessor for pandas Series.

    This function provides a consistent interface for accessing datetime
    properties of a pandas Series across different versions.

    Parameters
    ----------
    series : pd.Series
        The series with datetime data to get the accessor for

    Returns
    -------
    pd.Series.dt
        The datetime accessor for the series

    Examples
    --------
    >>> dt_accessor = get_datetime_accessor(date_series)
    >>> dt_accessor.year  # Access year component
    >>> dt_accessor.month  # Access month component
    """
    # Return the datetime accessor - consistent across pandas versions
    return series.dt


def get_string_accessor(series: pd.Series):
    """
    Get string accessor for pandas Series.

    This function provides a consistent interface for accessing string
    methods of a pandas Series across different versions.

    Parameters
    ----------
    series : pd.Series
        The series with string data to get the accessor for

    Returns
    -------
    pd.Series.str
        The string accessor for the series

    Examples
    --------
    >>> str_accessor = get_string_accessor(string_series)
    >>> str_accessor.lower()  # Convert to lowercase
    >>> str_accessor.contains('pattern')  # Check for pattern
    """
    # Return the string accessor - consistent across pandas versions
    return series.str


def safe_yfinance_download(
    tickers: str | list[str], proxy: str | None = None, **kwargs
) -> pd.DataFrame:
    """
    Safe yfinance download that handles proxy configuration properly.

    This function provides a wrapper around yfinance.download that handles
    proxy configuration differences between yfinance versions. It ensures
    compatibility with both old and new yfinance proxy configuration methods.

    Parameters
    ----------
    tickers : str or list
        Ticker symbols to download data for. Can be a single ticker string
        or a list of ticker symbols
    proxy : str, optional
        Proxy configuration string (e.g., 'http://proxy.server:port')
        Handled automatically based on yfinance version
    **kwargs
        Additional arguments passed to yfinance.download such as:
        - start: Start date for data download
        - end: End date for data download
        - period: Period to download (e.g., '1y', '6mo')
        - interval: Data interval (e.g., '1d', '1h')

    Returns
    -------
    pd.DataFrame
        Downloaded financial data with columns like Open, High, Low, Close, Volume

    Examples
    --------
    >>> data = safe_yfinance_download('AAPL', start='2020-01-01', end='2021-01-01')
    >>> data = safe_yfinance_download(['AAPL', 'MSFT'], period='1y')
    """
    # Handle proxy configuration based on yfinance version
    if proxy is not None:
        # Check if the new configuration method exists in yfinance
        if hasattr(yf, "set_config"):
            # New method: use set_config for global proxy configuration
            # This approach is preferred in newer yfinance versions
            yf.set_config(proxy=proxy)
            # Remove proxy from kwargs to avoid duplicate parameter error
            kwargs.pop("proxy", None)
        else:
            # Old method: pass proxy directly to download function
            # This is for backward compatibility with older yfinance versions
            kwargs["proxy"] = proxy

    # Suppress yfinance warnings about deprecation and future changes
    # This keeps the output clean while maintaining functionality
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")
        # Download the data using yfinance with all provided parameters
        result = yf.download(tickers, **kwargs)

        # Handle case where yfinance returns None (network issues, invalid ticker, etc.)
        if result is None:
            # Return empty DataFrame with standard yfinance columns
            return pd.DataFrame(
                columns=["Open", "High", "Low", "Close", "Volume", "Adj Close"]
            )

        return result
