# Модуль 5. Обработка обращений в LCEL

[Разбор работы](REFLECTION.md) · [Прогоны занятия 9](module_05/results09.txt)

Учебная симуляция. Передача специалисту означает выбор действия в карточке. Отправки заявок в рабочие системы нет.

## Подготовка в PowerShell

Запускайте из корня ветки module-05. Для живых вызовов укажите GIGACHAT_CREDENTIALS в локальном .env. Для собственного набора доверенных сертификатов предусмотрен GIGACHAT_CA_BUNDLE_FILE. Проверка TLS включена.

~~~powershell
py -3.11 -m venv .venv-m05
.\.venv-m05\Scripts\Activate.ps1
python -m pip install -r module_05/requirements.txt
cd module_05
python -m unittest discover -v
python rag_stub.py
~~~

## Занятие 9

Сценарий по умолчанию использует GigaChat-2 для классификации и генерации, а для поиска берёт локальные записи. Вызовы модели расходуют токены. С флагом --hr появляется пятая категория для кадрового шаблона.

~~~powershell
python simple_chain.py
python simple_chain.py --hr
~~~

Для необязательного режима --live-rag рядом с module_05 нужна папка module_04 из одноимённого модуля в ветке module-04. Установите зависимости обоих модулей в совместимое окружение и из module_04 выполните python ingestion.py --embedded. Затем из module_05 запустите python simple_chain.py --live-rag. Для сравнения двух формулировок в журнал дополнительно включены первые восемь фрагментов поиска, полученные через vector_store.search с limit=8.

## Занятие 10

[Диалог и расход контекста](module_05/dialog10.txt) · [Маршруты](module_05/routing10.txt)

Из папки module_05 запустите локальные проверки без ключей.

~~~powershell
python rag_lcel.py --stats
python multi_chain.py --dry
python multi_chain.py --dry --precise
~~~

Для проверки с GigaChat-2 выполните следующие команды.

~~~powershell
python rag_lcel.py
python multi_chain.py
~~~

Флаг --precise включает дополнительную обработку слова «газета». В обоих режимах ветки уточнения и передачи человеку возвращают готовый текст без обращения к модели. Примеры технических ответов иллюстрируют выбор ветки и не являются эксплуатационными инструкциями.
