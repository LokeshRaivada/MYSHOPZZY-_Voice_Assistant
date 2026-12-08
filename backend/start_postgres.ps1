$pgBin = "C:\Users\raiva\postgresql\pgsql\bin"
$pgData = "C:\Users\raiva\postgresql\data"
$pgLog = "C:\Users\raiva\postgresql\postgres.log"

& "$pgBin\pg_ctl.exe" -D $pgData -l $pgLog -w start
