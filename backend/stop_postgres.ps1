$pgBin = "C:\Users\raiva\postgresql\pgsql\bin"
$pgData = "C:\Users\raiva\postgresql\data"

& "$pgBin\pg_ctl.exe" -D $pgData -m fast stop
